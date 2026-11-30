import logging
import re
from typing import Sequence

import httpx

from app.config import Settings
from app.guidance import (
    UrgencyLevel,
    build_staff_explanation,
    get_approved_guidance,
)
from app.schemas import PredictionFactor

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You write a brief, clear, professional summary for emergency department triage staff "
    "by rewriting ONLY the approved facts provided below into 2 or 3 short, complete sentences.\n"
    "Strict rules:\n"
    "1. Output ONLY the final 2 or 3 sentences. Never include preambles such as "
    "'Here is the rewritten text:' or 'Summary:'.\n"
    "2. Keep the exact urgency estimate provided (Low, Medium, or High). Never present it as a KTAS level.\n"
    "3. Mention ONLY the verified supporting factors and missing/imputed inputs provided. "
    "Do NOT invent factors or mention hospital group or patients per hour.\n"
    "4. Include the approved next-step guidance and state that the estimate supports staff review "
    "and does not replace the clinician's assessment.\n"
    "5. Do NOT diagnose, invent clinical advice, recommend treatment or a waiting time, "
    "or tell staff to discharge or transfer a patient."
)

_PREAMBLE_RE = re.compile(
    r"^(?:here\s+is\s+(?:the\s+)?(?:rewritten|revised|updated)\s+(?:text|summary|explanation)\s*:?\s*|"
    r"(?:rewritten\s+text|summary|explanation)\s*:\s*)",
    re.IGNORECASE,
)

_FORBIDDEN_TERMS = (
    "ktas",
    "discharge",
    "transfer",
    "diagnos",
    "patients per hour",
    "hospital group",
)


def build_factor_explanation(
    urgency: UrgencyLevel,
    factors: Sequence[PredictionFactor] = (),
    imputed_fields: Sequence[str] = (),
) -> str:
    """Deterministic staff-facing explanation built strictly from verified model outputs."""
    factor_phrases = [f"{f.label.lower()} ({f.value})" for f in factors]
    return build_staff_explanation(
        urgency=urgency,
        factor_phrases=factor_phrases,
        imputed_labels=imputed_fields,
    )


class OllamaFormatter:
    def __init__(self, settings: Settings) -> None:
        self._enabled = settings.ollama_enabled
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model
        self._timeout = settings.ollama_timeout_seconds

    async def format_explanation(
        self,
        urgency: UrgencyLevel,
        factors: Sequence[PredictionFactor] = (),
        imputed_fields: Sequence[str] = (),
    ) -> tuple[str, bool]:
        """Return (explanation_text, formatted_by_ollama).

        Uses Ollama strictly to rewrite the backend-determined urgency label,
        verified model factors, missing/imputed inputs, and approved staff guidance
        into 2-3 clear sentences. Falls back to the deterministic backend explanation
        if Ollama is unavailable or output fails safety checks.
        """
        fallback = build_factor_explanation(urgency, factors, imputed_fields)

        if not self._enabled or not self._model:
            return fallback, False

        approved_guidance = get_approved_guidance(urgency)
        factor_lines = (
            "\n".join(f"- {f.label}: {f.value}" for f in factors)
            if factors
            else "- None highlighted"
        )
        imputed_line = ", ".join(imputed_fields) if imputed_fields else "None"

        user_prompt = (
            f"Model urgency estimate: {urgency}\n"
            f"Verified supporting inputs:\n{factor_lines}\n"
            f"Missing inputs imputed by the model: {imputed_line}\n"
            f"Approved staff guidance: {approved_guidance}\n"
            "Write 2 or 3 short, complete sentences for triage staff using only these facts."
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
            logger.info("Ollama unavailable; using backend staff explanation.")
            return fallback, False

        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str):
            return fallback, False

        cleaned = " ".join(content.strip().split())
        cleaned = _PREAMBLE_RE.sub("", cleaned).strip().strip('"').strip()
        if not cleaned or len(cleaned) > 550:
            return fallback, False

        lowered = cleaned.lower()
        if urgency.lower() not in lowered:
            return fallback, False

        # Reject if the LLM introduced a different urgency level.
        other_levels = {"low", "medium", "high"} - {urgency.lower()}
        if any(f"{lvl} urgency" in lowered for lvl in other_levels):
            return fallback, False

        # Reject forbidden clinical/protocol terms.
        if any(term in lowered for term in _FORBIDDEN_TERMS):
            return fallback, False

        # Ensure it reminds staff that this does not replace clinician assessment.
        if "clinician" not in lowered and "assessment" not in lowered:
            return fallback, False

        return cleaned, True
