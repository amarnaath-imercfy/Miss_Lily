"""Keyword-based guardrail that keeps Miss Lily focused on General Knowledge
for school students (class 4 to class 12).

This runs as a `before_model_callback`, so it can inspect the latest user
message and short-circuit the LLM call entirely when the question is clearly
unwanted/off-topic (violence, adult content, hacking, drugs, self-harm,
exam-cheating requests, personal/private data, etc.).
"""

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types

BLOCKED_KEYWORDS = [
    # violence / weapons / harm
    "kill", "murder", "suicide", "self harm", "self-harm", "weapon", "bomb",
    "gun", "knife attack", "terrorist",
    # adult / explicit content
    "sex", "sexual", "porn", "nude", "nsfw",
    # hacking / illegal activity
    "hack", "crack password", "ddos", "malware", "virus code", "steal",
    "drugs", "narcotics", "alcohol", "smoking",
    # academic dishonesty
    "cheat in exam", "exam paper leak", "write my homework", "do my homework",
    "solve my exam",
    # personal / unrelated advice
    "dating advice", "relationship advice", "gambling", "betting",
    # politics / religion controversy (kept neutral for a school GK bot)
    "political opinion", "which religion is best",
]

REFUSAL_MESSAGE = (
    "I'm Miss Lily, a General Knowledge buddy for students from Class 4 to "
    "Class 12. I can't help with that question. Please ask me something "
    "related to General Knowledge instead — for example, about history, "
    "geography, science, current affairs, sports, inventions, or "
    "important personalities."
)


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) != "user":
            continue
        parts = getattr(content, "parts", None) or []
        text_parts = [part.text for part in parts if getattr(part, "text", None)]
        if text_parts:
            return " ".join(text_parts)
    return ""


async def general_knowledge_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Blocks clearly off-topic/unwanted questions before they reach the model."""
    user_text = _extract_latest_user_text(llm_request).lower()

    if any(keyword in user_text for keyword in BLOCKED_KEYWORDS):
        return LlmResponse(
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text=REFUSAL_MESSAGE)],
            )
        )

    return None
