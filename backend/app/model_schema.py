"""Single authoritative definition of all model inputs for the Triage Bot.

Both backend validation, the chat intake flow, and the public /api/config endpoint
read from this module so field definitions are never duplicated.

Category code meanings are intentionally left empty until verified against an
official dataset dictionary or project source. Do not guess code meanings.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

ValueType = Literal["text", "number", "category"]

# Populate ONLY with category labels verified against the official KTAS data dictionary
# or a verified project source. Unverified codes are displayed as raw codes.
VERIFIED_CATEGORY_LABELS: dict[str, dict[str, str]] = {}


@dataclass(frozen=True)
class ModelFieldSpec:
    api_name: str
    model_column: str
    value_type: ValueType
    required: bool
    ask_in_chat: bool
    label: str
    description: str
    prompt: str
    aliases: tuple[str, ...] = field(default_factory=tuple)


MODEL_FIELDS: tuple[ModelFieldSpec, ...] = (
    ModelFieldSpec(
        api_name="complaint_text",
        model_column="Chief_complain",
        value_type="text",
        required=True,
        ask_in_chat=True,
        label="Main symptom",
        description="Short description of the main symptom or reason for the visit.",
        prompt="Please describe your main symptom.",
        aliases=("symptom", "complaint", "chief complaint", "main symptom"),
    ),
    ModelFieldSpec(
        api_name="age",
        model_column="Age",
        value_type="number",
        required=True,
        ask_in_chat=True,
        label="Age",
        description="Patient age in years.",
        prompt="What is your age?",
        aliases=("age",),
    ),
    ModelFieldSpec(
        api_name="sex",
        model_column="Sex",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Sex",
        description="Dataset category code for sex.",
        prompt="What is the dataset code for sex?",
        aliases=("sex",),
    ),
    ModelFieldSpec(
        api_name="arrival_type",
        model_column="Arrival mode",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Arrival mode",
        description="Dataset category code for arrival mode.",
        prompt="What is the dataset code for arrival mode?",
        aliases=("arrival", "arrival mode", "arrival type"),
    ),
    ModelFieldSpec(
        api_name="injury",
        model_column="Injury",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Injury",
        description="Dataset category code for injury status.",
        prompt="What is the dataset code for injury?",
        aliases=("injury",),
    ),
    ModelFieldSpec(
        api_name="pain_score",
        model_column="NRS_pain",
        value_type="number",
        required=True,
        ask_in_chat=True,
        label="Pain score",
        description="Numeric pain rating (NRS).",
        prompt="What is your numeric pain score?",
        aliases=("pain score", "nrs", "nrs pain"),
    ),
    ModelFieldSpec(
        api_name="mental_status",
        model_column="Mental",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Mental status",
        description="Dataset category code for mental status.",
        prompt="What is the dataset code for mental status?",
        aliases=("mental", "mental status"),
    ),
    ModelFieldSpec(
        api_name="group",
        model_column="Group",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Group",
        description="Dataset category code for hospital group.",
        prompt="What is the dataset code for group?",
        aliases=("group",),
    ),
    ModelFieldSpec(
        api_name="pain",
        model_column="Pain",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Pain indicator",
        description="Dataset category code for pain indicator.",
        prompt="What is the dataset code for pain indicator?",
        aliases=("pain", "pain indicator", "pain category"),
    ),
    ModelFieldSpec(
        api_name="systolic_bp",
        model_column="SBP",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Systolic blood pressure",
        description="Optional systolic blood pressure. Leave blank or skip if unknown.",
        prompt="What is your systolic blood pressure? (or type skip)",
        aliases=("sbp", "systolic", "systolic bp", "systolic blood pressure"),
    ),
    ModelFieldSpec(
        api_name="diastolic_bp",
        model_column="DBP",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Diastolic blood pressure",
        description="Optional diastolic blood pressure. Leave blank or skip if unknown.",
        prompt="What is your diastolic blood pressure? (or type skip)",
        aliases=("dbp", "diastolic", "diastolic bp", "diastolic blood pressure"),
    ),
    ModelFieldSpec(
        api_name="heart_rate",
        model_column="HR",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Heart rate",
        description="Optional heart rate. Leave blank or skip if unknown.",
        prompt="What is your heart rate? (or type skip)",
        aliases=("hr", "pulse", "heart rate"),
    ),
    ModelFieldSpec(
        api_name="respiratory_rate",
        model_column="RR",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Breathing rate",
        description="Optional breathing (respiratory) rate. Leave blank or skip if unknown.",
        prompt="What is your breathing rate? (or type skip)",
        aliases=("rr", "breathing", "breathing rate", "respiratory rate"),
    ),
    ModelFieldSpec(
        api_name="temperature",
        model_column="BT",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Temperature",
        description="Optional body temperature. Leave blank or skip if unknown.",
        prompt="What is your body temperature? (or type skip)",
        aliases=("bt", "temp", "temperature", "body temperature"),
    ),
    ModelFieldSpec(
        api_name="oxygen_saturation",
        model_column="Saturation",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Oxygen saturation",
        description="Optional oxygen saturation. Leave blank or skip if unknown.",
        prompt="What is your oxygen saturation? (or type skip)",
        aliases=("spo2", "o2", "oxygen", "saturation", "oxygen saturation"),
    ),
    ModelFieldSpec(
        api_name="patients_per_hour",
        model_column="Patients number per hour",
        value_type="number",
        required=False,
        ask_in_chat=False,
        label="Patients per hour",
        description="Optional emergency department arrivals per hour. Imputed by pipeline if omitted.",
        prompt="What is the patients-per-hour value? (or type skip)",
        aliases=("patients per hour", "patients_per_hour"),
    ),
)

FIELDS_BY_NAME: dict[str, ModelFieldSpec] = {spec.api_name: spec for spec in MODEL_FIELDS}
CHAT_FIELD_ORDER: tuple[str, ...] = tuple(
    spec.api_name for spec in MODEL_FIELDS if spec.ask_in_chat
)
OPTIONAL_FIELD_NAMES: frozenset[str] = frozenset(
    spec.api_name for spec in MODEL_FIELDS if not spec.required
)
DEFAULT_COLUMN_MAPPING: dict[str, str] = {
    spec.api_name: spec.model_column for spec in MODEL_FIELDS
}


def field_label(api_name: str) -> str:
    spec = FIELDS_BY_NAME.get(api_name)
    return spec.label.lower() if spec else api_name.replace("_", " ")


def resolve_field_alias(raw_name: str) -> str | None:
    """Resolve an API field name, display label, or alias to its canonical api_name."""
    cleaned = " ".join(raw_name.strip().lower().replace("_", " ").split())
    for spec in MODEL_FIELDS:
        if cleaned == spec.api_name.replace("_", " ") or cleaned == spec.label.lower():
            return spec.api_name
        if cleaned in spec.aliases:
            return spec.api_name
    return None


def get_verified_labels(api_name: str) -> dict[str, str]:
    return dict(VERIFIED_CATEGORY_LABELS.get(api_name, {}))


def format_category_options(api_name: str, allowed_values: list[Any]) -> str:
    """Format allowed category codes cleanly without inventing unverified labels."""
    verified = get_verified_labels(api_name)
    lines: list[str] = []
    has_unverified = False
    for code in allowed_values:
        label = verified.get(str(code))
        if label:
            lines.append(f"{code}. {label}")
        else:
            has_unverified = True
            lines.append(str(code))

    if has_unverified and not verified:
        return (
            "Allowed dataset codes (meanings not yet verified in project docs):\n"
            + "\n".join(lines)
        )
    return "Reply with a number:\n" + "\n".join(lines)
