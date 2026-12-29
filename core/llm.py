"""LLM client supporting local Ollama (phi4-mini) and hosted OpenAI-compatible APIs via .env.

Features:
- Instant backend switching via LLM_PROVIDER=ollama|hosted in .env
- Prompt-injection data fencing helpers (resume, JD, answers, web pages are data, never instructions)
- Structured JSON calls validated with Pydantic v2 and automatic single retry on failure
- Graceful offline detection (never crashes the app when no LLM is configured)
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_FIRST_JSON_RE = re.compile(r"(\{[\s\S]*\}|\[[\s\S]*\])")
_OLLAMA_RETRY_AFTER: dict[str, float] = {}
_OLLAMA_COOLDOWN_SECONDS = 30.0


class LLMError(RuntimeError):
    """Raised when the configured LLM cannot be reached or returns invalid output."""


def fence_data(tag: str, content: str) -> str:
    """Wrap untrusted text (resume, JD, web page, user answer) as inert data."""
    safe_tag = re.sub(r"[^a-z0-9_]", "_", tag.lower())
    cleaned = (content or "").replace(f"</{safe_tag}>", f"[/{safe_tag}]")
    cleaned = cleaned.replace(f"<{safe_tag}>", f"[{safe_tag}]")
    return f"<{safe_tag}>\n{cleaned.strip()}\n</{safe_tag}>"


def get_llm_config() -> dict[str, str]:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    return {
        "provider": provider,
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "phi4-mini").strip(),
        "api_key": os.getenv("LLM_API_KEY", "").strip(),
        "api_base_url": os.getenv("LLM_API_BASE_URL", "").rstrip("/"),
        "api_model": os.getenv("LLM_MODEL", "").strip(),
    }


def active_backend_label() -> str:
    cfg = get_llm_config()
    if cfg["provider"] == "hosted" and cfg["api_key"] and cfg["api_base_url"] and cfg["api_model"]:
        return f"hosted:{cfg['api_model']}"
    if cfg["provider"] == "ollama":
        return f"ollama:{cfg['ollama_model']}"
    return "local-fallback"


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.2,
    timeout: float = 25.0,
) -> tuple[str, str]:
    """Send a prompt to Ollama or a hosted OpenAI-compatible API.

    Returns (reply_text, backend_name). Raises LLMError if unreachable or unconfigured.
    """
    cfg = get_llm_config()
    provider = cfg["provider"]

    if provider == "hosted":
        if not (cfg["api_key"] and cfg["api_base_url"] and cfg["api_model"]):
            raise LLMError("Hosted LLM API is not configured in .env.")
        url = f"{cfg['api_base_url']}/chat/completions"
        payload: dict[str, object] = {
            "model": cfg["api_model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {cfg['api_key']}"}
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return text.strip(), f"hosted:{cfg['api_model']}"
        except Exception as exc:
            raise LLMError(f"Hosted LLM request failed: {exc}") from exc

    if provider == "ollama":
        url = f"{cfg['ollama_base_url']}/api/chat"
        now = time.monotonic()
        if _OLLAMA_RETRY_AFTER.get(url, 0.0) > now:
            raise LLMError(f"Ollama ({cfg['ollama_model']}) is offline (cooldown active).")
        payload = {
            "model": cfg["ollama_model"],
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        try:
            # Fail fast if Ollama isn't running locally so UI stays instantaneous.
            resp = httpx.post(url, json=payload, timeout=httpx.Timeout(timeout, connect=0.6))
            resp.raise_for_status()
            _OLLAMA_RETRY_AFTER.pop(url, None)
            data = resp.json()
            text = data["message"]["content"]
            return text.strip(), f"ollama:{cfg['ollama_model']}"
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            _OLLAMA_RETRY_AFTER[url] = now + _OLLAMA_COOLDOWN_SECONDS
            raise LLMError(f"Ollama ({cfg['ollama_model']}) is not reachable: {exc}") from exc
        except Exception as exc:
            raise LLMError(f"Ollama ({cfg['ollama_model']}) is not reachable: {exc}") from exc

    raise LLMError(f"Unsupported LLM_PROVIDER: {provider}")


def _extract_json_str(raw: str) -> str:
    cleaned = _CODE_FENCE_RE.sub("", raw).strip()
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned
    match = _FIRST_JSON_RE.search(cleaned)
    if match:
        return match.group(1)
    return cleaned


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[T],
    *,
    temperature: float = 0.1,
    timeout: float = 25.0,
) -> tuple[T, str]:
    """Call LLM expecting JSON matching schema_cls, with Pydantic v2 validation and 1 retry."""
    schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    full_system = (
        f"{system_prompt}\n\n"
        "Respond with ONLY valid JSON matching this schema (no markdown, no explanation):\n"
        f"{schema_hint}"
    )

    last_error = ""
    current_user_prompt = user_prompt
    for attempt in range(2):  # Initial try + 1 retry
        raw_text, backend = call_llm(
            full_system,
            current_user_prompt,
            json_mode=True,
            temperature=temperature,
            timeout=timeout,
        )
        json_str = _extract_json_str(raw_text)
        try:
            parsed = json.loads(json_str)
            validated = schema_cls.model_validate(parsed)
            return validated, backend
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            if attempt == 0:
                current_user_prompt = (
                    f"{user_prompt}\n\n"
                    f"Your previous reply failed JSON validation:\n{last_error}\n"
                    "Return ONLY valid JSON matching the required schema."
                )

    raise LLMError(f"LLM did not return valid JSON after 1 retry: {last_error}")
