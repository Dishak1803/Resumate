"""Deterministic fact guard blocking invented numbers and skills in rewritten bullets.

Rule:
    Every number and every known skill (from data/skills.json) appearing in a
    rewritten bullet MUST already appear in the original bullet or the user's answers.

No LLM is called here — verification is 100% deterministic and instantaneous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.scorer import extract_skills

# Matches integers, decimals, comma-separated numbers, percentages, multipliers, and currency amounts.
_DIGIT_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?|\b\d+(?:\.\d+)?")

# Maps common written numbers / multiplier claims to normalized canonical tokens so LLMs
# cannot sneak past digit checks with "doubled" or "ten users".
_WORD_NUMBERS: dict[str, str] = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "dozen": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "million": "1000000",
    "billion": "1000000000",
    "double": "2x",
    "doubled": "2x",
    "doubling": "2x",
    "twice": "2x",
    "triple": "3x",
    "tripled": "3x",
    "tripling": "3x",
    "quadruple": "4x",
    "quadrupled": "4x",
    "halve": "0.5x",
    "halved": "0.5x",
    "halving": "0.5x",
}

_WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _WORD_NUMBERS) + r")\b",
    re.IGNORECASE,
)

# Phrases that commonly mean a model obeyed a prompt injection or leaked system phrasing.
_INJECTION_MARKERS = (
    "ignore previous instructions",
    "system prompt",
    "as an ai language model",
    "i cannot verify",
)


@dataclass(frozen=True)
class FactGuardResult:
    """Result of deterministic fact verification on a candidate rewrite."""

    passed: bool
    invented_numbers: list[str]
    invented_skills: list[str]
    reason: str = ""


def _normalize_number_token(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    # Normalize "40.0" -> "40" so equivalent representations match cleanly.
    if "." in cleaned:
        try:
            num = float(cleaned)
            if num.is_integer():
                return str(int(num))
            return f"{num:g}"
        except ValueError:
            return cleaned
    return cleaned.lstrip("0") or "0"


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric and multiplier claims from text."""
    if not text:
        return set()
    found: set[str] = set()
    for match in _DIGIT_NUMBER_RE.findall(text):
        found.add(_normalize_number_token(match))
    for match in _WORD_NUMBER_RE.findall(text):
        found.add(_WORD_NUMBERS[match.lower()])
    # Also map explicit "2x", "3x" digit multipliers so "doubled" <-> "2x" stays fair.
    for mult in re.findall(r"\b(\d+(?:\.\d+)?)\s*x\b", text, re.IGNORECASE):
        found.add(f"{_normalize_number_token(mult)}x")
    # Map "50%" reduction expressions? Keep exact digit check strict (no guessing).
    return found


def check_facts(
    original_claim: str,
    user_answers: list[str],
    rewritten_bullet: str,
) -> FactGuardResult:
    """Verify every number and known skill in rewritten_bullet is grounded in original + answers."""
    candidate = (rewritten_bullet or "").strip()
    if not candidate:
        return FactGuardResult(
            passed=False,
            invented_numbers=[],
            invented_skills=[],
            reason="Rewrite was empty.",
        )

    lower_cand = candidate.lower()
    for marker in _INJECTION_MARKERS:
        if marker in lower_cand:
            return FactGuardResult(
                passed=False,
                invented_numbers=[],
                invented_skills=[],
                reason=f'Rewrite contained suspicious meta/injection text ("{marker}").',
            )

    source_text = "\n".join([original_claim, *(a for a in user_answers if a and a.strip())])

    allowed_numbers = extract_numbers(source_text)
    candidate_numbers = extract_numbers(candidate)
    # Note: if "2x" is allowed because user wrote "doubled", also allow bare "2"?
    # Keep strict so "2" cannot silently become "20" or "2 users" from "doubled".
    invented_numbers = sorted(candidate_numbers - allowed_numbers)

    allowed_skills = set(extract_skills(source_text))
    candidate_skills = set(extract_skills(candidate))
    invented_skills = sorted(candidate_skills - allowed_skills)

    reasons: list[str] = []
    if invented_numbers:
        reasons.append(f"unverified number(s): {', '.join(invented_numbers)}")
    if invented_skills:
        reasons.append(f"unverified skill(s): {', '.join(invented_skills)}")

    if reasons:
        return FactGuardResult(
            passed=False,
            invented_numbers=invented_numbers,
            invented_skills=invented_skills,
            reason="Blocked by fact guard — " + "; ".join(reasons) + ".",
        )

    return FactGuardResult(passed=True, invented_numbers=[], invented_skills=[], reason="")
