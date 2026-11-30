import logging

import httpx

from app.config import Settings
from app.guidance import UrgencyLevel, build_template_explanation, get_approved_guidance

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You rewrite a fixed triage urgency label and approved guidance into 2 short, "
    "calm, plain-language sentences. Rules:\n"
    "1. Keep the exact urgency label provided (Low, Medium, or High).\n"
    "2. Do NOT diagnose the user or speculate about medical conditions.\n"
    "3. Do NOT invent clinical advice, medications, treatments, or next steps "
    "beyond the approved guidance.\n"
    "4. Clearly state that this is an estimate from an educational prototype and "
    "to consult a qualified healthcare professional for care decisions."
)


class OllamaFormatter:
    def __init__(self, settings: Settings) -> None:
        self._enabled = settings.ollama_enabled
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model
        self._timeout = settings.ollama_timeout_seconds

    async def format_explanation(self, urgency: UrgencyLevel) -> tuple[str, bool]:
        """Return (explanation_text, formatted_by_ollama).

        Only passes the backend-determined urgency label and approved neutral guidance
        to Ollama. Falls back to a deterministic template if Ollama is unavailable.
        """
        approved_guidance = get_approved_guidance(urgency)
        fallback = build_template_explanation(urgency)

        if not self._enabled or not self._model:
            return fallback, False

        user_prompt = (
            f"Urgency rating: {urgency}\n"
            f"Approved guidance: {approved_guidance}\n"
            "Rewrite this clearly in 2 brief plain-language sentences."
        )

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/api/chat",
                    json={
                        "model": self._model,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError):
            logger.info("Ollama unavailable; using template triage explanation.")
            return fallback, False

        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str):
            return fallback, False

        cleaned = " ".join(content.strip().split())
        if not cleaned or len(cleaned) > 400:
            return fallback, False

        lowered = cleaned.lower()
        if urgency.lower() not in lowered:
            return fallback, False

        # Reject if the LLM introduced a different urgency level.
        other_levels = {"low", "medium", "high"} - {urgency.lower()}
        if any(f"{lvl} urgency" in lowered for lvl in other_levels):
            return fallback, False

        return cleaned, True
