"""Approved staff-facing guidance and explanation templates.

No hospital-specific clinical protocol files exist in this repository.
Per project requirements, do not invent clinical advice, treatment, waiting
times, discharge/transfer instructions, or KTAS mappings.
"""

from typing import Literal, Sequence

UrgencyLevel = Literal["Low", "Medium", "High"]

STAFF_DEFAULT_GUIDANCE = (
    "Complete the hospital's normal triage assessment; this estimate supports "
    "staff review and does not replace the clinician's assessment."
)

APPROVED_GUIDANCE_BY_URGENCY: dict[UrgencyLevel, str] = {
    "Low": STAFF_DEFAULT_GUIDANCE,
    "Medium": STAFF_DEFAULT_GUIDANCE,
    "High": STAFF_DEFAULT_GUIDANCE,
}


def get_approved_guidance(urgency: UrgencyLevel) -> str:
    return APPROVED_GUIDANCE_BY_URGENCY[urgency]


def _join_phrases(items: Sequence[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def build_staff_explanation(
    urgency: UrgencyLevel,
    factor_phrases: Sequence[str] = (),
    imputed_labels: Sequence[str] = (),
) -> str:
    """Build a 2-3 sentence deterministic staff-facing explanation."""
    sentences: list[str] = []

    if factor_phrases:
        sentences.append(
            f"The model estimates {urgency} urgency, supported by {_join_phrases(factor_phrases)}."
        )
    else:
        sentences.append(f"The model estimates {urgency} urgency based on the entered patient inputs.")

    if imputed_labels:
        lowered = [label.lower() for label in imputed_labels]
        sentences.append(
            f"Missing inputs ({_join_phrases(lowered)}) were imputed by the model and should be verified during review."
        )

    sentences.append(get_approved_guidance(urgency))
    return " ".join(sentences)
