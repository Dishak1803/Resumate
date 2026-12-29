"""ResuMate Streamlit UI — Gemini-style conversational chatbot with Stage 2 interrogation.

Workflow steps persisted in st.session_state["step"]:
    upload -> score -> question -> follow_up -> rewrite -> finished

Run with:
    streamlit run ui/app.py
"""

from __future__ import annotations

import base64
import html
import os
import time
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"
ALLOWED_EXTENSIONS = (".pdf", ".docx")

# Brand palette matching ui/assets/logo.png
CORAL = "#C94A3F"
CORAL_SOFT = "#FDF2F1"
SLATE_BLUE = "#4A6FA5"
BG_SOFT = "#F6F8FC"
GREEN_BG = "#E8F5E9"
GREEN_FG = "#1B5E20"

st.set_page_config(
    page_title="ResuMate",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

          html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          }}
          .stApp {{
            background:
              radial-gradient(900px 420px at 50% -60px, rgba(74, 111, 165, 0.08), transparent 65%),
              radial-gradient(700px 360px at 85% 15%, rgba(201, 74, 63, 0.07), transparent 60%),
              #FFFFFF;
          }}
          .block-container {{
            max-width: 840px;
            padding-top: 1.4rem;
            padding-bottom: 8rem;
          }}
          header[data-testid="stHeader"] {{
            background: transparent;
          }}
          section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #F6F8FC 0%, #F1F5FB 100%);
            border-right: 1px solid #E2E8F0;
          }}
          section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.1rem;
            padding-bottom: 1rem;
          }}
          .rm-brand-name {{
            font-size: 1.28rem;
            font-weight: 800;
            color: {CORAL};
            letter-spacing: -0.03em;
            line-height: 1.1;
          }}
          .rm-brand-sub {{
            font-size: 0.73rem;
            color: #64748B;
            font-weight: 500;
          }}
          .rm-greeting {{
            text-align: center;
            padding: 3.1rem 1rem 1.7rem 1rem;
          }}
          .rm-hero-logo {{
            width: 78px;
            height: 78px;
            border-radius: 20px;
            box-shadow: 0 12px 30px rgba(201, 74, 63, 0.16), 0 4px 10px rgba(15, 23, 42, 0.06);
            margin-bottom: 6px;
          }}
          .rm-hero-pill {{
            display: inline-block;
            padding: 4px 12px;
            margin-top: 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {SLATE_BLUE};
            background: rgba(74, 111, 165, 0.09);
            border: 1px solid rgba(74, 111, 165, 0.18);
          }}
          .rm-greeting-title {{
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            line-height: 1.15;
            background: linear-gradient(100deg, {CORAL} 0%, #D96B43 45%, {SLATE_BLUE} 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0.55rem 0 0.45rem 0;
          }}
          .rm-greeting-sub {{
            font-size: 1.03rem;
            color: #64748B;
            max-width: 520px;
            margin: 0 auto;
            line-height: 1.5;
          }}
          div[data-testid="stChatMessage"] {{
            background-color: transparent;
            padding: 0.75rem 0.6rem;
            border-radius: 16px;
          }}
          div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
            background: linear-gradient(135deg, #F6F8FC 0%, #EFF4FA 100%);
            border: 1px solid #E5EAF2;
            padding: 0.85rem 1.1rem;
            margin: 0.45rem 0;
            border-radius: 20px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
          }}
          .rm-chip {{
            display: inline-block;
            padding: 4px 11px;
            margin: 3px 5px 3px 0;
            border-radius: 999px;
            font-size: 0.79rem;
            font-weight: 600;
            letter-spacing: -0.01em;
          }}
          .rm-chip-ok {{
            background: {GREEN_BG};
            color: {GREEN_FG};
            border: 1px solid #BFE3C1;
          }}
          .rm-chip-miss {{
            background: {CORAL_SOFT};
            color: {CORAL};
            border: 1px solid #F3C8C4;
          }}
          .rm-rating-pill {{
            display: inline-block;
            padding: 5px 12px;
            margin: 4px 0 8px 0;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            background: #EEF2FF;
            color: {SLATE_BLUE};
            border: 1px solid #C7D2FE;
          }}
          .rm-rating-weak {{
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
          }}
          .rm-score-box {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {CORAL};
            border-radius: 16px;
            padding: 16px 20px;
            margin: 8px 0 12px 0;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
          }}
          .rm-score-num {{
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: {CORAL};
          }}
          .rm-progress-track {{
            width: 100%;
            height: 8px;
            background: #EDF2F7;
            border-radius: 999px;
            overflow: hidden;
            margin: 10px 0 8px 0;
          }}
          .rm-progress-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, {CORAL} 0%, {SLATE_BLUE} 100%);
            transition: width 0.4s ease;
          }}
          .rm-evidence {{
            border-left: 3px solid {SLATE_BLUE};
            padding: 8px 13px;
            margin: 6px 0;
            background: #F8FAFC;
            border: 1px solid #E8EDF5;
            border-left-width: 3px;
            border-left-color: {SLATE_BLUE};
            border-radius: 10px;
            font-size: 0.89rem;
            color: #1E293B;
          }}
          .rm-claim {{
            border: 1px solid #F6D8D5;
            border-left: 3px solid {CORAL};
            padding: 9px 13px;
            margin: 6px 0;
            background: {CORAL_SOFT};
            border-radius: 10px;
            font-size: 0.90rem;
            color: #1E293B;
          }}
          .rm-diff-old {{
            border: 1px solid #E2E8F0;
            border-left: 3px solid #94A3B8;
            background: #F8FAFC;
            padding: 10px 14px;
            border-radius: 10px;
            margin: 6px 0;
            font-size: 0.90rem;
            color: #475569;
          }}
          .rm-diff-new {{
            border: 1px solid #BBF7D0;
            border-left: 3px solid #16A34A;
            background: {GREEN_BG};
            padding: 10px 14px;
            border-radius: 10px;
            margin: 6px 0;
            font-size: 0.92rem;
            color: {GREEN_FG};
            font-weight: 500;
          }}
          .rm-profile {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 10px 12px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            margin-top: 8px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
          }}
          .rm-avatar-img {{
            width: 40px;
            height: 40px;
            border-radius: 50%;
            object-fit: cover;
            border: 2px solid #E2E8F0;
            flex-shrink: 0;
          }}
          .rm-avatar-initials {{
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: linear-gradient(135deg, {CORAL}, {SLATE_BLUE});
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.95rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 3px 8px rgba(74, 111, 165, 0.25);
          }}
          .rm-profile-name {{
            font-size: 0.91rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
          }}
          .rm-profile-meta {{
            font-size: 0.73rem;
            color: #64748B;
          }}
          /* Modern pill action buttons with soft lift */
          div.stButton > button {{
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.86rem;
            transition: all 0.16s ease;
          }}
          div.stButton > button[kind="secondary"] {{
            background: #FFFFFF;
            border: 1px solid #DCE3EF;
            color: #1E293B;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
          }}
          div.stButton > button[kind="secondary"]:hover {{
            border-color: {SLATE_BLUE};
            color: {SLATE_BLUE};
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(74, 111, 165, 0.12);
          }}
          div.stButton > button[kind="primary"] {{
            background: linear-gradient(95deg, {CORAL} 0%, #D96B43 100%);
            border: none;
            color: #FFFFFF;
            box-shadow: 0 4px 14px rgba(201, 74, 63, 0.28);
          }}
          div.stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(201, 74, 63, 0.36);
          }}
          /* Sidebar history rows */
          section[data-testid="stSidebar"] button[kind="secondary"] {{
            text-align: left;
            justify-content: flex-start;
            border: 1px solid transparent;
            background: transparent;
            color: #1E293B;
            font-size: 0.84rem;
            font-weight: 500;
            padding: 0.46rem 0.72rem;
            border-radius: 12px;
            box-shadow: none;
          }}
          section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
            background: #E6ECF5;
            border-color: #D5DFEE;
            transform: none;
            box-shadow: none;
          }}
          section[data-testid="stSidebar"] button[kind="primary"] {{
            background: #FFFFFF;
            color: {CORAL};
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            font-weight: 700;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
          }}
          section[data-testid="stSidebar"] button[kind="primary"]:hover {{
            background: {CORAL_SOFT};
            border-color: {CORAL};
            transform: none;
          }}
          @keyframes rm-pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.45; }}
          }}
          .rm-status-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
            animation: rm-pulse 2.2s ease-in-out infinite;
          }}
          div[data-testid="stPopover"] > button {{
            border-radius: 999px;
            border: 1px solid #CBD5E1;
            background: #FFFFFF;
            color: #1E293B;
            font-weight: 600;
            padding: 0.38rem 0.95rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
          }}
          div[data-testid="stPopover"] > button:hover {{
            border-color: {CORAL};
            color: {CORAL};
          }}
          /* Sleek floating bottom chat bar */
          div[data-testid="stChatInput"] {{
            border-radius: 26px !important;
            border: 1px solid #DCE3EF !important;
            box-shadow: 0 8px 28px rgba(15, 23, 42, 0.08) !important;
          }}
          div[data-testid="stChatInput"]:focus-within {{
            border-color: {CORAL} !important;
            box-shadow: 0 8px 28px rgba(201, 74, 63, 0.14) !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "step": "upload",  # upload | score | question | follow_up | rewrite | finished
        "scan": None,
        "messages": [],
        "claim_idx": 0,
        "active_rewrite": None,
        "results": [],  # list of {original, rewritten, status}
        "voice_transcript": "",
        "voice_error": None,
        "tts_audio": {},  # message index -> (bytes, media_type)
        "mock_active": False,
        "mock_questions": [],
        "mock_idx": 0,
        "mock_asked_at": None,
        "mock_results": [],
        "error": None,
        "llm_backend": "",
        "user_name": "Disha",
        "user_role": "Job Seeker",
        "user_avatar_b64": None,
        "user_avatar_mime": "image/png",
        "pending_prompt": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "U"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _check_backend() -> tuple[bool, str]:
    try:
        r = httpx.get(f"{API_BASE_URL}/", timeout=2.0)
        if r.status_code == 200:
            return True, r.json().get("llm_configured", "")
    except httpx.HTTPError:
        pass
    return False, ""


def _fetch_history() -> list[dict[str, Any]]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/scans", params={"limit": 20}, timeout=4.0)
        if resp.status_code == 200:
            return resp.json()
    except httpx.HTTPError:
        pass
    return []


def _reset_chat() -> None:
    st.session_state["step"] = "upload"
    st.session_state["scan"] = None
    st.session_state["messages"] = []
    st.session_state["claim_idx"] = 0
    st.session_state["active_rewrite"] = None
    st.session_state["results"] = []
    st.session_state["voice_transcript"] = ""
    st.session_state["voice_error"] = None
    st.session_state["tts_audio"] = {}
    st.session_state["mock_active"] = False
    st.session_state["mock_questions"] = []
    st.session_state["mock_idx"] = 0
    st.session_state["mock_asked_at"] = None
    st.session_state["mock_results"] = []
    st.session_state["error"] = None
    st.session_state["pending_prompt"] = None


def _build_initial_scan_messages(scan: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": (
                f"Compare my resume against **{scan.get('role')}** at "
                f"**{scan.get('company')}** ({scan.get('city')})."
            ),
        },
        {
            "role": "assistant",
            "type": "scan_report",
            "scan": scan,
            "content": (
                f"Here is your evidence-grounded match for **{scan.get('role')}** "
                f"at **{scan.get('company')}**."
            ),
        },
    ]


def _load_scan_by_id(scan_id: int) -> None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/scans/{scan_id}", timeout=6.0)
        if resp.status_code != 200:
            st.session_state["error"] = f"Could not load scan #{scan_id}."
            return
    except httpx.HTTPError as exc:
        st.session_state["error"] = f"Could not reach backend: {exc}"
        return

    scan = resp.json()
    st.session_state["error"] = None
    st.session_state["scan"] = scan
    st.session_state["step"] = "score"
    st.session_state["claim_idx"] = 0
    st.session_state["active_rewrite"] = None
    st.session_state["results"] = []
    st.session_state["messages"] = _build_initial_scan_messages(scan)
    st.rerun()


def _submit_scan(resume_file, company: str, role: str, city: str, jd: str) -> None:
    if resume_file is None:
        st.session_state["error"] = "Attach a PDF or DOCX resume first."
        return
    if not resume_file.name.lower().endswith(ALLOWED_EXTENSIONS):
        st.session_state["error"] = "Only PDF (.pdf) and DOCX (.docx) files are accepted."
        return
    if not all(x.strip() for x in (company, role, city, jd)):
        st.session_state["error"] = "Please fill in Company, Role, City, and Job Description."
        return

    try:
        with st.spinner("Reading your resume, scoring Job Description match, and flagging weak claims..."):
            resp = httpx.post(
                f"{API_BASE_URL}/scans",
                files={
                    "resume": (
                        resume_file.name,
                        resume_file.getvalue(),
                        resume_file.type or "application/octet-stream",
                    )
                },
                data={
                    "company": company.strip(),
                    "role": role.strip(),
                    "city": city.strip(),
                    "jd": jd.strip(),
                },
                timeout=60.0,
            )
    except httpx.ConnectError:
        st.session_state["error"] = (
            f"Backend isn't running at {API_BASE_URL}. Start it with: uvicorn api.main:app --reload"
        )
        return
    except httpx.TimeoutException:
        st.session_state["error"] = "The scan timed out. Please try again."
        return
    except httpx.HTTPError as exc:
        st.session_state["error"] = f"Network error: {exc}"
        return

    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        st.session_state["error"] = f"Scan failed: {detail}"
        return

    scan = resp.json()
    st.session_state["error"] = None
    st.session_state["scan"] = scan
    st.session_state["step"] = "score"
    st.session_state["claim_idx"] = 0
    st.session_state["active_rewrite"] = None
    st.session_state["results"] = []
    st.session_state["messages"] = _build_initial_scan_messages(scan)
    st.rerun()


def _current_claim() -> dict[str, Any] | None:
    scan = st.session_state.get("scan")
    if not scan:
        return None
    claims = scan.get("claims") or []
    idx = st.session_state.get("claim_idx", 0)
    if 0 <= idx < len(claims):
        return claims[idx]
    return None


def _ask_next_claim() -> None:
    scan = st.session_state.get("scan")
    claims = (scan.get("claims") or []) if scan else []
    idx = st.session_state["claim_idx"]

    if idx >= len(claims):
        st.session_state["step"] = "finished"
        st.session_state["active_rewrite"] = None
        results = st.session_state["results"]
        accepted = sum(1 for r in results if r["status"] == "accepted")
        rejected = sum(1 for r in results if r["status"] == "rejected")
        skipped = sum(1 for r in results if r["status"] == "skipped")
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "type": "summary",
                "results": list(results),
                "content": (
                    f"All done! Summary: **{accepted} accepted**, **{rejected} rejected**, "
                    f"**{skipped} skipped**. You can keep chatting below or download the placeholder PDF."
                ),
            }
        )
        return

    claim = claims[idx]
    st.session_state["step"] = "question"
    st.session_state["active_rewrite"] = None
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "type": "claim_question",
            "index": idx + 1,
            "total": len(claims),
            "claim_text": claim["text"],
            "question": claim["question"],
            "content": claim["question"],
        }
    )


def _start_practice() -> None:
    st.session_state["claim_idx"] = 0
    st.session_state["results"] = []
    st.session_state["active_rewrite"] = None
    _ask_next_claim()
    st.rerun()


def _handle_claim_answer(text: str, *, skipped: bool = False) -> None:
    claim = _current_claim()
    if not claim:
        return

    if skipped:
        st.session_state["messages"].append({"role": "user", "content": "_(Skipped this bullet)_"})
    else:
        st.session_state["messages"].append({"role": "user", "content": text})

    try:
        resp = httpx.post(
            f"{API_BASE_URL}/claims/{claim['id']}/answers",
            json={"text": "" if skipped else text, "skipped": skipped},
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        st.session_state["error"] = f"Could not save answer: {exc}"
        return

    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text) if "json" in resp.headers.get("content-type", "") else resp.text
        st.session_state["error"] = f"Answer error: {detail}"
        return

    data = resp.json()
    st.session_state["error"] = None

    if skipped:
        st.session_state["results"].append(
            {"original": claim["text"], "rewritten": None, "status": "skipped"}
        )
        st.session_state["messages"].append(
            {"role": "assistant", "content": "No problem — skipping that bullet and moving to the next one."}
        )
        st.session_state["claim_idx"] += 1
        _ask_next_claim()
        st.rerun()
        return

    rating = data.get("rating")
    if data["status"] == "follow_up" and data.get("follow_up_question"):
        st.session_state["step"] = "follow_up"
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "type": "follow_up",
                "rating": rating,
                "content": data["follow_up_question"],
            }
        )
        st.rerun()
        return

    # Done answering this claim — immediately request fact-guarded rewrite.
    try:
        with st.spinner("Drafting rewrite and running deterministic fact guard..."):
            rw_resp = httpx.post(f"{API_BASE_URL}/claims/{claim['id']}/rewrite", timeout=40.0)
        if rw_resp.status_code != 200:
            st.session_state["error"] = f"Rewrite failed: {rw_resp.text}"
            return
        rw = rw_resp.json()
    except httpx.HTTPError as exc:
        st.session_state["error"] = f"Rewrite request failed: {exc}"
        return

    st.session_state["active_rewrite"] = rw
    st.session_state["step"] = "rewrite"
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "type": "rewrite_diff",
            "rating": rating,
            "original": rw["original"],
            "rewritten": rw.get("rewritten"),
            "error": rw.get("error"),
            "content": "Here's your fact-checked before vs after:" if rw.get("rewritten") else "Fact guard blocked this rewrite:",
        }
    )
    st.rerun()


def _record_decision(accepted: bool) -> None:
    claim = _current_claim()
    rw = st.session_state.get("active_rewrite")
    if not claim or not rw:
        return

    if rw.get("rewritten"):
        try:
            resp = httpx.post(
                f"{API_BASE_URL}/claims/{claim['id']}/decision",
                json={"accepted": accepted},
                timeout=10.0,
            )
            if resp.status_code != 200:
                st.session_state["error"] = f"Could not save decision: {resp.text}"
                return
        except httpx.HTTPError as exc:
            st.session_state["error"] = f"Could not reach backend: {exc}"
            return

    status = "accepted" if (accepted and rw.get("rewritten")) else "rejected"
    st.session_state["results"].append(
        {"original": rw["original"], "rewritten": rw.get("rewritten"), "status": status}
    )
    label = "Accepted rewrite ✅" if status == "accepted" else "Kept original bullet"
    st.session_state["messages"].append({"role": "user", "content": label})
    st.session_state["active_rewrite"] = None
    st.session_state["claim_idx"] += 1
    _ask_next_claim()
    st.rerun()


def _fetch_company_card(*, refresh: bool = False) -> None:
    scan = st.session_state.get("scan")
    if not scan:
        return
    try:
        with st.spinner(f"Researching {scan.get('company')} hiring rounds & requirements..."):
            params = {"refresh": "true"} if refresh else None
            resp = httpx.get(
                f"{API_BASE_URL}/scans/{scan['scan_id']}/company",
                params=params,
                timeout=30.0,
            )
    except httpx.HTTPError as exc:
        st.session_state["error"] = f"Could not load Company Lens: {exc}"
        return

    if resp.status_code != 200:
        st.session_state["error"] = f"Company Lens error: {resp.text}"
        return

    card = resp.json()
    st.session_state["error"] = None
    if not refresh:
        st.session_state["messages"].append(
            {"role": "user", "content": f"Show me Company Lens for **{card['company']}** ({card['city']})."}
        )
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "type": "company_card",
            "card": card,
            "content": f"Company Lens for **{card['company']}** — {card['role']} ({card['city']})",
        }
    )
    st.rerun()


def _render_company_card(card: dict[str, Any]) -> None:
    ctype = html.escape(str(card.get("type", "other")))
    wtype = html.escape(str(card.get("work_type", "other")))
    reliable = bool(card.get("reliable_source_found"))
    notice = card.get("notice") or ""
    rounds_source = card.get("hiring_rounds_source", "typical_pattern")

    st.markdown(
        f"""
        <div class="rm-score-box" style="border-left-color:{SLATE_BLUE};">
          <div style="font-size:0.74rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;">
            Company Lens
          </div>
          <div style="margin-top:4px;font-size:1.15rem;font-weight:700;color:#1E293B;">
            {html.escape(card.get('company', ''))} &nbsp;
            <span class="rm-chip" style="background:#EEF2FF;color:{SLATE_BLUE};border:1px solid #C7D2FE;">{ctype}</span>
            <span class="rm-chip" style="background:{CORAL_SOFT};color:{CORAL};border:1px solid #F3C8C4;">{wtype}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if notice:
        if reliable or rounds_source == "web_search":
            st.caption(f"✅ {notice}")
        else:
            st.warning(notice)

    rounds = card.get("hiring_rounds") or []
    if rounds:
        badge = "From live web search" if rounds_source == "web_search" else f"Typical {ctype} pattern — verify on official careers page"
        st.markdown(f"**Hiring rounds** · *({badge})*")
        for r in rounds:
            st.markdown(
                f"<div class='rm-evidence' style='margin:4px 0;'>{html.escape(r)}</div>",
                unsafe_allow_html=True,
            )

    reqs = card.get("company_requirements") or []
    if reqs:
        st.markdown("**Key company / Job Description requirements**")
        for rq in reqs:
            st.markdown(f"- {rq}")

    if card.get("tips"):
        st.markdown("**Tailored tips**")
        for t in card["tips"]:
            st.markdown(f"- {t}")

    if card.get("questions"):
        st.markdown("**Likely interview questions**")
        for q in card["questions"]:
            st.markdown(f"- {q}")

    if card.get("country_tips"):
        st.markdown("**Country tips**")
        for ct in card["country_tips"]:
            st.markdown(f"- {ct}")

    sources = card.get("sources") or []
    link_cols = st.columns([1.4, 1.1, 2.0])
    with link_cols[0]:
        if card.get("map_link"):
            st.link_button("📍 Open Maps", card["map_link"], use_container_width=True)
    with link_cols[1]:
        if st.button("🔄 Refresh live", key=f"refresh_co_{card.get('scan_id')}_{id(card)}", use_container_width=True):
            _fetch_company_card(refresh=True)
    with link_cols[2]:
        if sources:
            st.markdown(
                "**Sources:** " + " · ".join(f"[{s['title']}]({s['url']})" for s in sources[:4])
            )


def _send_contextual_chat(user_text: str) -> None:
    st.session_state["messages"].append({"role": "user", "content": user_text})
    scan = st.session_state.get("scan")
    history = [
        {"role": m["role"], "content": str(m.get("content", ""))}
        for m in st.session_state["messages"][-7:-1]
        if m.get("content")
    ]
    try:
        resp = httpx.post(
            f"{API_BASE_URL}/chat",
            json={
                "message": user_text,
                "scan_id": scan["scan_id"] if scan else None,
                "history": history,
            },
            timeout=25.0,
        )
        if resp.status_code == 200:
            body = resp.json()
            reply = body["reply"]
            st.session_state["llm_backend"] = body.get("backend", "")
        else:
            reply = "Backend returned an unexpected error — please try again."
    except httpx.HTTPError:
        reply = (
            f"I can't reach the backend at `{API_BASE_URL}` right now. "
            "Make sure `uvicorn api.main:app --reload` is running!"
        )
    st.session_state["messages"].append({"role": "assistant", "content": reply})
    st.rerun()


def _render_rating_pill(rating: dict[str, Any] | None) -> None:
    if not rating:
        return
    cls = "rm-rating-pill rm-rating-weak" if rating.get("is_vague") else "rm-rating-pill"
    label = "Vague — 1 follow-up" if rating.get("is_vague") else "Strong answer"
    st.markdown(
        f'<span class="{cls}">'
        f"Specificity {rating['specificity']}/2 · Ownership {rating['ownership']}/2 · "
        f"Result {rating['result']}/2 · Total {rating['total']}/6 ({label})</span>",
        unsafe_allow_html=True,
    )


def _render_scan_report(scan: dict[str, Any]) -> None:
    matched = scan.get("matched") or []
    missing = scan.get("missing") or []
    reqs = scan.get("requirement_matches") or []
    claims = scan.get("claims") or []
    backend = scan.get("embedding_backend") or "local"
    lang = scan.get("language") or "en"
    ocr_tag = " · OCR" if scan.get("used_ocr") else ""
    lang_tag = f" · lang:{html.escape(lang)}" if lang else ""

    score_val = max(0.0, min(100.0, float(scan["score"])))
    st.markdown(
        f"""
        <div class="rm-score-box">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
            <span style="font-size:0.74rem;color:#64748B;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;">
              Job Description Match Score (not ATS score)
            </span>
            <span style="font-size:0.73rem;color:#64748B;">Scan #{scan['scan_id']}{ocr_tag}{lang_tag}</span>
          </div>
          <div style="display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-top:4px;">
            <span class="rm-score-num">{score_val:.1f}<span style="font-size:1rem;color:#64748B;font-weight:600;"> / 100</span></span>
            <span class="rm-rating-pill" style="margin:0;">Coverage {scan['skill_coverage']:.1f}%</span>
            <span class="rm-rating-pill" style="margin:0;background:#FDF2F1;color:{CORAL};border-color:#F3C8C4;">Similarity {scan['semantic_similarity']:.1f}%</span>
          </div>
          <div class="rm-progress-track">
            <div class="rm-progress-fill" style="width:{score_val:.1f}%;"></div>
          </div>
          <div style="font-size:0.78rem;color:#64748B;">
            Formula: <strong>0.6 × Skill Coverage + 0.4 × Semantic Similarity</strong> &nbsp;·&nbsp; Engine: <code>{html.escape(backend)}</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    matched_html = (
        "".join(f'<span class="rm-chip rm-chip-ok">{html.escape(s)}</span>' for s in matched)
        if matched
        else '<span style="color:#64748B;font-size:0.82rem;">None detected</span>'
    )
    if missing:
        missing_html = "".join(f'<span class="rm-chip rm-chip-miss">{html.escape(s)}</span>' for s in missing)
    elif matched:
        missing_html = f'<span style="color:{GREEN_FG};font-size:0.82rem;">All detected Job Description skills matched!</span>'
    else:
        missing_html = (
            '<span style="color:#92400E;font-size:0.82rem;">'
            "No recognized skills were found in the Job Description — paste the full job description "
            "(responsibilities + required skills) for an accurate score.</span>"
        )
    st.markdown(
        f"<div style='margin:6px 0 4px 0;font-size:0.84rem;'><strong>Matched ({len(matched)}):</strong><br>{matched_html}</div>"
        f"<div style='margin:6px 0 10px 0;font-size:0.84rem;'><strong>Missing ({len(missing)}):</strong><br>{missing_html}</div>",
        unsafe_allow_html=True,
    )

    if not matched and not missing:
        st.warning(
            "Your Job Description was very short (no technical skills recognized), so skill coverage defaulted to 0%. "
            "Paste the **full job description** (requirements + tech stack) to get a realistic Job Description match score!"
        )

    if reqs:
        with st.expander(f"Line-by-line evidence ({len(reqs)} Job Description requirements)", expanded=False):
            for item in reqs:
                st.markdown(
                    f"""
                    <div class="rm-evidence">
                      <strong style="color:{SLATE_BLUE};">{item['similarity']:.0f}% match</strong> — {html.escape(item['requirement'])}<br>
                      <span style="color:#475569;">Closest line: “{html.escape(item['best_resume_line'])}”</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if claims:
        with st.expander(f"{len(claims)} weak bullets spotted in your resume", expanded=False):
            for idx, claim in enumerate(claims, start=1):
                st.markdown(
                    f"""
                    <div class="rm-claim">
                      <strong style="color:{CORAL};">#{idx}</strong> “{html.escape(claim['text'])}”
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_sidebar(backend_ok: bool, llm_cfg: str) -> None:
    with st.sidebar:
        logo_col, name_col = st.columns([1, 3.2], vertical_alignment="center")
        with logo_col:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=42)
        with name_col:
            dot_color = "#16A34A" if backend_ok else "#DC2626"
            status_text = "Online" if backend_ok else "Backend offline"
            st.markdown(
                f"<div class='rm-brand-name'>ResuMate</div>"
                f"<div class='rm-brand-sub'>"
                f"<span class='rm-status-dot' style='background:{dot_color};'></span>{status_text}"
                f"</div>",
                unsafe_allow_html=True,
            )

        if st.button("＋  New chat", type="primary", use_container_width=True):
            _reset_chat()
            st.rerun()

        active_llm = st.session_state.get("llm_backend") or llm_cfg
        if active_llm:
            st.caption(f"Chat engine: `{active_llm}`")

        st.markdown(
            "<div style='font-size:0.74rem;font-weight:600;color:#64748B;"
            "text-transform:uppercase;letter-spacing:0.06em;margin:14px 0 6px 4px;'>Recent</div>",
            unsafe_allow_html=True,
        )

        history = _fetch_history()
        active_id = st.session_state["scan"]["scan_id"] if st.session_state.get("scan") else None

        if not history:
            st.caption("No scans yet. Attach a resume in the chat to begin.")
        else:
            for item in history:
                prefix = "● " if item["scan_id"] == active_id else "💬 "
                label = f"{prefix}{item['company']} · {item['role']} ({item['score']:.0f}%)"
                if st.button(
                    label,
                    key=f"hist_{item['scan_id']}",
                    use_container_width=True,
                    help=f"{item['city']} · {item['created_at']} · {item['matched_count']} matched, {item['missing_count']} missing",
                ):
                    _load_scan_by_id(item["scan_id"])

        st.markdown("<div style='height:10vh'></div>", unsafe_allow_html=True)
        st.divider()

        name = st.session_state["user_name"]
        role = st.session_state["user_role"]
        avatar_b64 = st.session_state["user_avatar_b64"]
        if avatar_b64:
            mime = st.session_state["user_avatar_mime"]
            avatar_html = f'<img class="rm-avatar-img" src="data:{mime};base64,{avatar_b64}" alt="avatar" />'
        else:
            avatar_html = f'<div class="rm-avatar-initials">{html.escape(_initials(name))}</div>'

        st.markdown(
            f"""
            <div class="rm-profile">
              {avatar_html}
              <div style="overflow:hidden;">
                <div class="rm-profile-name">{html.escape(name)}</div>
                <div class="rm-profile-meta">{html.escape(role)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.popover("Edit profile", use_container_width=True):
            new_name = st.text_input("Display name", value=name)
            new_role = st.text_input("Title / goal", value=role)
            avatar_file = st.file_uploader(
                "Profile picture",
                type=["png", "jpg", "jpeg", "webp"],
                key="avatar_uploader",
            )
            if st.button("Save profile", use_container_width=True):
                st.session_state["user_name"] = new_name.strip() or "User"
                st.session_state["user_role"] = new_role.strip() or "Job Seeker"
                if avatar_file is not None:
                    st.session_state["user_avatar_b64"] = base64.b64encode(
                        avatar_file.getvalue()
                    ).decode("ascii")
                    st.session_state["user_avatar_mime"] = avatar_file.type or "image/png"
                st.rerun()


def _user_avatar_param():
    b64 = st.session_state.get("user_avatar_b64")
    return base64.b64decode(b64) if b64 else None


def _fetch_report_bytes(scan_id: int) -> bytes | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/scans/{scan_id}/report", timeout=15.0)
        if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
            return resp.content
    except httpx.HTTPError:
        pass
    return None


def _build_mock_questions(scan: dict[str, Any] | None) -> list[str]:
    if not scan:
        return [
            "Tell me about yourself and one technical project you are proud of.",
            "Describe a tricky bug or challenge you solved personally and how you verified the fix.",
            "Tell me about a time you had to learn a new tool or concept quickly.",
        ]
    qs: list[str] = [
        f"In 30 seconds, why are you a good fit for the {scan.get('role')} role at {scan.get('company')}?"
    ]
    for c in (scan.get("claims") or [])[:2]:
        qs.append(c["question"])
    missing = scan.get("missing") or []
    if missing:
        qs.append(
            f"The Job Description asks for {missing[0]}. Have you used it honestly, or how would you ramp up on it?"
        )
    return qs[:4]


def _ask_mock_question() -> None:
    qs = st.session_state["mock_questions"]
    idx = st.session_state["mock_idx"]
    if idx >= len(qs):
        st.session_state["mock_active"] = False
        st.session_state["mock_asked_at"] = None
        results = st.session_state["mock_results"]
        if results:
            avg_conf = sum(r["confidence_score"] for r in results) / len(results)
            avg_wpm = sum(r["wpm"] for r in results) / len(results)
            tot_fillers = sum(r["filler_count"] for r in results)
            tot_reps = sum(r["repetition_count"] for r in results)
            tot_pauses = sum(r["long_pause_count"] for r in results)
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "type": "mock_summary",
                    "content": (
                        f"Mock interview complete! Across **{len(results)} voice answer(s)**:\n\n"
                        f"- **Avg Delivery Confidence:** {avg_conf:.0f}/100\n"
                        f"- **Avg Speaking Pace:** {avg_wpm:.0f} WPM *(target 120–160 WPM)*\n"
                        f"- **Total Filler Words:** {tot_fillers}\n"
                        f"- **Total Stutters / Repetitions:** {tot_reps}\n"
                        f"- **Total Long Pauses (≥1.5s):** {tot_pauses}"
                    ),
                }
            )
        return

    q_text = qs[idx]
    msg_idx = len(st.session_state["messages"])
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "type": "mock_question",
            "index": idx + 1,
            "total": len(qs),
            "content": q_text,
        }
    )
    # Pre-synthesize spoken question so it plays automatically like a voice message.
    try:
        resp = httpx.post(f"{API_BASE_URL}/tts", json={"text": q_text}, timeout=15.0)
        if resp.status_code == 200:
            st.session_state["tts_audio"][msg_idx] = (
                resp.content,
                resp.headers.get("content-type", "audio/wav"),
            )
    except httpx.HTTPError:
        pass
    st.session_state["mock_asked_at"] = time.time()


def _start_mock_interview() -> None:
    st.session_state["mock_active"] = True
    st.session_state["mock_questions"] = _build_mock_questions(st.session_state.get("scan"))
    st.session_state["mock_idx"] = 0
    st.session_state["mock_results"] = []
    st.session_state["voice_transcript"] = ""
    st.session_state["voice_error"] = None
    _ask_mock_question()
    st.rerun()


def _handle_mock_voice_answer(audio_file) -> None:
    qs = st.session_state["mock_questions"]
    idx = st.session_state["mock_idx"]
    q_text = qs[idx] if idx < len(qs) else ""
    asked_at = st.session_state.get("mock_asked_at")
    latency = round(max(0.0, time.time() - asked_at), 1) if asked_at else None

    data: dict[str, Any] = {"question": q_text}
    if latency is not None:
        data["response_time_sec"] = str(latency)

    try:
        with st.spinner("Analyzing your voice (pace, fillers, stutters, pauses, confidence)..."):
            resp = httpx.post(
                f"{API_BASE_URL}/interview/analyze",
                files={
                    "audio": (
                        getattr(audio_file, "name", None) or "mock_answer.wav",
                        audio_file.getvalue(),
                        getattr(audio_file, "type", None) or "audio/wav",
                    )
                },
                data=data,
                timeout=60.0,
            )
    except httpx.HTTPError as exc:
        st.session_state["voice_error"] = f"Voice analysis failed: {exc}"
        return

    if resp.status_code != 200:
        detail = (
            resp.json().get("detail", resp.text)
            if "json" in resp.headers.get("content-type", "")
            else resp.text
        )
        st.session_state["voice_error"] = f"Voice analysis issue: {detail}"
        return

    result = resp.json()
    st.session_state["voice_error"] = None
    st.session_state["mock_results"].append(result)
    st.session_state["messages"].append(
        {"role": "user", "content": f"🎤 {result['transcript']}"}
    )
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "type": "mock_feedback",
            "metrics": result,
            "content": "Here is your voice delivery & answer feedback:",
        }
    )
    st.session_state["mock_idx"] += 1
    _ask_mock_question()
    st.rerun()


def _render_mock_feedback(m: dict[str, Any]) -> None:
    conf = float(m.get("confidence_score", 0.0))
    color = GREEN_FG if conf >= 75 else ("#92400E" if conf >= 50 else CORAL)
    latency_txt = f"{m['response_time_sec']:.1f}s" if m.get("response_time_sec") is not None else "n/a"
    st.markdown(
        f"""
        <div class="rm-score-box" style="border-left-color:{color};">
          <div style="font-size:0.74rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;">
            Live Voice Delivery Metrics (measured from your audio)
          </div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:6px;font-size:0.88rem;color:#1E293B;">
            <span><strong style="color:{color};font-size:1.15rem;">{conf:.0f}/100</strong> Confidence</span>
            <span><strong>{m['wpm']:.0f}</strong> WPM</span>
            <span><strong>{latency_txt}</strong> Response time</span>
            <span><strong>{m['filler_count']}</strong> Fillers</span>
            <span><strong>{m['repetition_count']}</strong> Stutters</span>
            <span><strong>{m['long_pause_count']}</strong> Pauses (≥1.5s)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if m.get("rating"):
        _render_rating_pill(m["rating"])
    for tip in (m.get("coaching_tips") or []):
        st.markdown(f"- {tip}")


def _transcribe_audio_bytes(audio_file) -> None:
    """Send recorded audio from the Gemini-style chat bar mic to POST /transcribe."""
    try:
        with st.spinner("Transcribing your voice message..."):
            resp = httpx.post(
                f"{API_BASE_URL}/transcribe",
                files={
                    "audio": (
                        getattr(audio_file, "name", None) or "voice.wav",
                        audio_file.getvalue(),
                        getattr(audio_file, "type", None) or "audio/wav",
                    )
                },
                timeout=60.0,
            )
        if resp.status_code == 200:
            st.session_state["voice_transcript"] = resp.json().get("text", "")
            st.session_state["voice_error"] = None
        else:
            detail = (
                resp.json().get("detail", resp.text)
                if "json" in resp.headers.get("content-type", "")
                else resp.text
            )
            st.session_state["voice_error"] = f"Voice unavailable: {detail}. You can still type below."
    except httpx.HTTPError as exc:
        st.session_state["voice_error"] = f"Microphone transcription failed: {exc}. You can still type below."


def _render_editable_transcript() -> None:
    """Show editable voice transcript right above the chat bar whenever audio was captured."""
    if st.session_state.get("voice_error"):
        st.warning(st.session_state["voice_error"])
        if st.button("Dismiss voice notice", key="dismiss_voice_err"):
            st.session_state["voice_error"] = None
            st.rerun()

    transcript = st.session_state.get("voice_transcript", "")
    if not transcript:
        return

    with st.container(border=True):
        edited = st.text_area(
            "Voice transcript (edit any mistake before sending):",
            value=transcript,
            height=78,
            key="global_voice_transcript_editor",
        )
        c_send, c_discard = st.columns([1.4, 1.0])
        with c_send:
            if st.button("Send Transcript", type="primary", use_container_width=True, key="send_global_tx"):
                clean = edited.strip()
                st.session_state["voice_transcript"] = ""
                st.session_state["voice_error"] = None
                if clean:
                    if st.session_state["step"] in ("question", "follow_up"):
                        _handle_claim_answer(clean, skipped=False)
                    else:
                        _send_contextual_chat(clean)
        with c_discard:
            if st.button("Discard", use_container_width=True, key="discard_global_tx"):
                st.session_state["voice_transcript"] = ""
                st.session_state["voice_error"] = None
                st.rerun()


def _speak_question(msg_idx: int, text: str) -> None:
    try:
        with st.spinner("Generating audio..."):
            resp = httpx.post(f"{API_BASE_URL}/tts", json={"text": text}, timeout=20.0)
        if resp.status_code == 200:
            st.session_state["tts_audio"][msg_idx] = (
                resp.content,
                resp.headers.get("content-type", "audio/wav"),
            )
        else:
            detail = resp.json().get("detail", resp.text) if "json" in resp.headers.get("content-type", "") else resp.text
            st.warning(f"Spoken question unavailable: {detail}")
    except httpx.HTTPError as exc:
        st.warning(f"Could not generate audio: {exc}")


def _render_action_bar() -> None:
    step = st.session_state["step"]
    scan = st.session_state.get("scan")

    if st.session_state.get("mock_active"):
        idx = st.session_state["mock_idx"] + 1
        tot = len(st.session_state["mock_questions"])
        c1, c2 = st.columns([1.2, 2.8])
        with c1:
            if st.button("⏹ End Mock Interview", use_container_width=True):
                st.session_state["mock_active"] = False
                st.session_state["mock_asked_at"] = None
                st.rerun()
        with c2:
            st.caption(f"🎙 Live Mock Interview · Question {min(idx, tot)}/{tot} · Tap the mic below to answer by voice!")
        return

    if step == "score" and scan and scan.get("claims"):
        c1, c2, c3, c4 = st.columns([1.6, 1.3, 1.0, 1.1])
        with c1:
            if st.button(
                f"▶ Practice ({len(scan['claims'])})",
                type="primary",
                use_container_width=True,
            ):
                _start_practice()
        with c2:
            if st.button("🎙 Mock Interview", use_container_width=True):
                _start_mock_interview()
        with c3:
            if st.button("🏢 Company", use_container_width=True):
                _fetch_company_card()
        with c4:
            _render_attach_popover()
        return

    if step in ("question", "follow_up"):
        c1, c2, c3 = st.columns([1.2, 2.2, 1.0])
        with c1:
            if st.button("⏭ Skip this bullet", use_container_width=True):
                st.session_state["voice_transcript"] = ""
                _handle_claim_answer("", skipped=True)
        with c2:
            idx = st.session_state["claim_idx"] + 1
            tot = len(scan.get("claims") or []) if scan else 0
            st.caption(
                f"Bullet {idx}/{tot} · "
                + ("Follow-up — type or tap the mic below" if step == "follow_up" else "Type or tap the mic below")
            )
        with c3:
            _render_attach_popover()
        return

    if step == "rewrite":
        rw = st.session_state.get("active_rewrite") or {}
        if rw.get("rewritten"):
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Accept Rewrite", type="primary", use_container_width=True):
                    _record_decision(True)
            with c2:
                if st.button("✕ Reject (keep original)", use_container_width=True):
                    _record_decision(False)
        else:
            if st.button("Continue to next bullet →", type="primary", use_container_width=True):
                _record_decision(False)
        return

    c_attach, c_comp, c_rep = st.columns([1.4, 1.2, 1.4])
    with c_attach:
        _render_attach_popover()
    if step == "finished" and scan:
        with c_comp:
            if st.button("🏢 Company", use_container_width=True):
                _fetch_company_card()
        with c_rep:
            pdf_bytes = _fetch_report_bytes(scan["scan_id"])
            if pdf_bytes:
                st.download_button(
                    "📄 Download PDF",
                    data=pdf_bytes,
                    file_name=f"resumate-report-{scan['scan_id']}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.caption("Report unavailable (check backend)")


def _render_attach_popover() -> None:
    with st.popover("📎 Attach Resume & Job Description", use_container_width=True):
        resume_file = st.file_uploader(
            "Resume (PDF or DOCX)",
            type=["pdf", "docx"],
            key="chat_resume_upload",
            help="Parsed in memory only — never saved to disk.",
        )
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            company = st.text_input("Company", placeholder="Stripe", key="chat_company")
        with fc2:
            role = st.text_input("Role", placeholder="Backend Eng", key="chat_role")
        with fc3:
            city = st.text_input("City", placeholder="Bengaluru", key="chat_city")
        jd = st.text_area(
            "Job Description",
            height=140,
            placeholder="Paste the FULL job description (requirements, skills, responsibilities) — e.g. 'Seeking a Web Developer with HTML, CSS, JavaScript, React, REST APIs, and Git...'",
            key="chat_jd",
            help="Very short Job Descriptions like 'making apps' contain zero extractable skills and will score near 0%.",
        )
        if st.button("Analyze Resume", type="primary", use_container_width=True):
            _submit_scan(resume_file, company, role, city, jd)


def _render_empty_state() -> None:
    name = html.escape(st.session_state["user_name"].split()[0] or "there")
    logo_html = ""
    if LOGO_PATH.exists():
        b64_logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_html = f'<img class="rm-hero-logo" src="data:image/png;base64,{b64_logo}" alt="ResuMate logo" />'

    st.markdown(
        f"""
        <div class="rm-greeting">
          {logo_html}
          <div><span class="rm-hero-pill">Zero Invented Numbers · Evidence-First Coach</span></div>
          <div class="rm-greeting-title">Hello, {name}</div>
          <p class="rm-greeting-sub">
            Compare your resume to any Job Description, practice live by voice, and rewrite bullets using only real facts.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button("🎙 Live Mock Interview", use_container_width=True):
            _start_mock_interview()
    with s2:
        if st.button("🎯 How is my score calculated?", use_container_width=True):
            st.session_state["pending_prompt"] = "How is my Job Description match score calculated?"
            st.rerun()
    with s3:
        if st.button("👋 Hi! What can you do?", use_container_width=True):
            st.session_state["pending_prompt"] = "Hi! What can you do?"
            st.rerun()


def main() -> None:
    _init_state()
    _inject_styles()

    backend_ok, llm_cfg = _check_backend()
    _render_sidebar(backend_ok, llm_cfg)

    if not backend_ok:
        st.warning(
            f"Backend is offline at `{API_BASE_URL}`. Run `uvicorn api.main:app --reload` in a terminal."
        )

    if st.session_state.get("error"):
        st.error(st.session_state["error"])

    assistant_avatar = str(LOGO_PATH) if LOGO_PATH.exists() else None
    user_avatar = _user_avatar_param()

    if not st.session_state["messages"]:
        _render_empty_state()
    else:
        for msg_idx, msg in enumerate(st.session_state["messages"]):
            role = msg["role"]
            avatar = assistant_avatar if role == "assistant" else user_avatar
            with st.chat_message(role, avatar=avatar):
                mtype = msg.get("type")
                if mtype == "scan_report" and msg.get("scan"):
                    st.markdown(msg["content"])
                    _render_scan_report(msg["scan"])
                elif mtype == "company_card" and msg.get("card"):
                    _render_company_card(msg["card"])
                elif mtype == "mock_question":
                    st.markdown(f"**🎙 Mock Question {msg['index']}/{msg['total']}**\n\n{msg['content']}")
                    if msg_idx in st.session_state["tts_audio"]:
                        audio_bytes, mime = st.session_state["tts_audio"][msg_idx]
                        is_latest = msg_idx == len(st.session_state["messages"]) - 1
                        st.audio(audio_bytes, format=mime, autoplay=is_latest)
                    elif st.button("🔊 Play voice question", key=f"mock_tts_{msg_idx}"):
                        _speak_question(msg_idx, msg["content"])
                elif mtype == "mock_feedback" and msg.get("metrics"):
                    _render_mock_feedback(msg["metrics"])
                elif mtype == "mock_summary":
                    st.markdown(msg["content"])
                elif mtype == "claim_question":
                    st.markdown(
                        f"**Weak Bullet {msg['index']}/{msg['total']}**"
                        f"<div class='rm-claim'>“{html.escape(msg['claim_text'])}”</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(msg["question"])
                    if st.button("🔊 Hear question", key=f"tts_{msg_idx}"):
                        _speak_question(msg_idx, msg["question"])
                    if msg_idx in st.session_state["tts_audio"]:
                        audio_bytes, mime = st.session_state["tts_audio"][msg_idx]
                        st.audio(audio_bytes, format=mime)
                elif mtype == "follow_up":
                    _render_rating_pill(msg.get("rating"))
                    st.markdown(msg["content"])
                    if st.button("🔊 Hear follow-up", key=f"tts_{msg_idx}"):
                        _speak_question(msg_idx, msg["content"])
                    if msg_idx in st.session_state["tts_audio"]:
                        audio_bytes, mime = st.session_state["tts_audio"][msg_idx]
                        st.audio(audio_bytes, format=mime)
                elif mtype == "rewrite_diff":
                    _render_rating_pill(msg.get("rating"))
                    st.markdown(f"**{msg['content']}**")
                    st.markdown(
                        f"<div class='rm-diff-old'><strong>Before:</strong> {html.escape(msg['original'])}</div>",
                        unsafe_allow_html=True,
                    )
                    if msg.get("rewritten"):
                        st.markdown(
                            f"<div class='rm-diff-new'><strong>After (fact-guard verified ✅):</strong> "
                            f"{html.escape(msg['rewritten'])}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.error(msg.get("error") or "Rewrite rejected by fact guard.")
                elif mtype == "summary":
                    st.markdown(msg["content"])
                    for idx, r in enumerate(msg.get("results") or [], start=1):
                        badge = {"accepted": "✅ Accepted", "rejected": "↩ Kept original", "skipped": "⏭ Skipped"}.get(r["status"], r["status"])
                        text = r["rewritten"] if (r["status"] == "accepted" and r.get("rewritten")) else r["original"]
                        st.markdown(f"- **#{idx} ({badge}):** {text}")
                else:
                    st.markdown(msg["content"])

    _render_editable_transcript()
    _render_action_bar()

    step = st.session_state["step"]
    placeholder = (
        "Answer the recruiter question or tap the mic..."
        if step in ("question", "follow_up")
        else "Say hi, tap the mic to speak, or ask about your score and gaps..."
    )
    chat_val = st.chat_input(
        placeholder,
        accept_audio=True,
        audio_sample_rate=16000,
    )

    prompt = ""
    audio_file = None
    if chat_val is not None:
        if isinstance(chat_val, str):
            prompt = chat_val.strip()
        else:
            prompt = str(chat_val.get("text") or "").strip()
            audio_file = getattr(chat_val, "audio", None) or chat_val.get("audio")

    if audio_file is not None:
        if st.session_state.get("mock_active"):
            _handle_mock_voice_answer(audio_file)
        else:
            _transcribe_audio_bytes(audio_file)
        st.rerun()

    if not prompt and st.session_state.get("pending_prompt"):
        prompt = st.session_state.pop("pending_prompt")

    if prompt:
        st.session_state["error"] = None
        if step in ("question", "follow_up"):
            _handle_claim_answer(prompt, skipped=False)
        else:
            _send_contextual_chat(prompt)


if __name__ == "__main__":
    main()
