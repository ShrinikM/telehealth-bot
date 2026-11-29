"""Approved neutral guidance messages.

No project-specific clinical guidance files exist in this repository.
Per project requirements, do not invent clinical protocols or medical advice.
"""

from typing import Literal

UrgencyLevel = Literal["Low", "Medium", "High"]

NEUTRAL_GUIDANCE = (
    "This urgency rating is an estimate from an educational prototype and is not "
    "a medical diagnosis or clinical advice. Please consult a qualified healthcare "
    "professional for care decisions."
)

APPROVED_GUIDANCE_BY_URGENCY: dict[UrgencyLevel, str] = {
    "Low": NEUTRAL_GUIDANCE,
    "Medium": NEUTRAL_GUIDANCE,
    "High": NEUTRAL_GUIDANCE,
}


def get_approved_guidance(urgency: UrgencyLevel) -> str:
    return APPROVED_GUIDANCE_BY_URGENCY[urgency]


def build_template_explanation(urgency: UrgencyLevel) -> str:
    return f"Estimated urgency: {urgency}. {get_approved_guidance(urgency)}"
