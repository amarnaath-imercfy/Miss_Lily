"""Locks the student's identity for the whole session.

The very first message a student sends is expected to be in this exact
format:

    Student Name : Amar
    Grade : 5

`lock_student_profile` (a `before_agent_callback`) reads that first message,
stores the name/grade in session state, and marks the profile as locked.
Every later turn just reuses the locked name/grade — a student can't change
their registered name/grade mid-session by resending the same lines.
"""

import re

from google.adk.agents.callback_context import CallbackContext

_NAME_RE = re.compile(r"student\s*name\s*:\s*(.+)", re.IGNORECASE)
_GRADE_RE = re.compile(r"grade\s*:\s*(.+)", re.IGNORECASE)


def _latest_user_text(callback_context: CallbackContext) -> str:
    user_content = callback_context.user_content
    if not user_content or not user_content.parts:
        return ""
    return " ".join(
        part.text for part in user_content.parts if getattr(part, "text", None)
    )


async def lock_student_profile(callback_context: CallbackContext) -> None:
    state = callback_context.state

    if state.get("profile_locked"):
        # Identity already locked for this session: ignore any later
        # "Student Name :" / "Grade :" text and keep answering GK questions.
        state["is_registration_turn"] = False
        return

    text = _latest_user_text(callback_context)
    name_match = _NAME_RE.search(text)
    grade_match = _GRADE_RE.search(text)

    if name_match and grade_match:
        state["student_name"] = name_match.group(1).strip()
        state["student_grade"] = grade_match.group(1).strip()
        state["profile_locked"] = True
        state["is_registration_turn"] = True
    else:
        state["is_registration_turn"] = False
