"""Single authoritative backend configuration for all model inputs.

Defines every model feature's section, patient-facing label, question, unit,
helper text, required status, and category choices. Backend validation, chat,
and GET /api/config all read from this module so nothing is duplicated in the UI.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

ValueType = Literal["text", "number", "category"]
FieldSection = Literal["patient", "symptoms", "vitals", "hospital"]

# Ordered (model_code, display_label) choices for each categorical model input.
# The first element is the exact string value expected by the trained OneHotEncoder.
VERIFIED_CATEGORY_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    "sex": (
        ("2", "Male"),
        ("1", "Female"),
    ),
    "group": (
        ("1", "Local ED"),
        ("2", "Regional ED"),
    ),
    "arrival_type": (
        ("1", "Walking"),
        ("2", "Ambulance (119)"),
        ("3", "Private car"),
        ("4", "Private ambulance"),
        ("5", "Public transportation (police, etc.)"),
        ("6", "Wheelchair"),
        ("7", "Other"),
    ),
    "injury": (
        ("1", "No injury"),
        ("2", "Injury"),
    ),
    "mental_status": (
        ("1", "Alert"),
        ("2", "Verbal response"),
        ("3", "Pain response"),
        ("4", "Unconscious"),
    ),
    # Trained OneHotEncoder categories for Pain are ['0', '1'] (never send '2').
    # Notebook rows confirm '1' = Pain; '0' = No pain is model-compatible but
    # unverified against raw data.csv because data.csv is not in the workspace.
    "pain": (
        ("1", "Pain"),
        ("0", "No pain"),
    ),
}

@dataclass(frozen=True)
class ModelFieldSpec:
    api_name: str
    model_column: str
    section: FieldSection
    value_type: ValueType
    required: bool
    ask_in_chat: bool
    label: str
    description: str
    question: str
    unit: str | None = None
    helper_text: str | None = None
    allow_unknown: bool = False
    aliases: tuple[str, ...] = field(default_factory=tuple)


MODEL_FIELDS: tuple[ModelFieldSpec, ...] = (
    # --- Patient information ---
    ModelFieldSpec(
        api_name="age",
        model_column="Age",
        section="patient",
        value_type="number",
        required=True,
        ask_in_chat=True,
        label="Age",
        description="Patient age in years.",
        question="What is your age (in years)?",
        unit="years",
        aliases=("age",),
    ),
    ModelFieldSpec(
        api_name="sex",
        model_column="Sex",
        section="patient",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Sex",
        description="Patient sex.",
        question="What is your sex?",
        aliases=("sex",),
    ),
    ModelFieldSpec(
        api_name="arrival_type",
        model_column="Arrival mode",
        section="patient",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Arrival mode",
        description="How the patient arrived at the emergency department.",
        question="How did you get to the emergency department?",
        aliases=("arrival", "arrival mode", "arrival type"),
    ),
    # --- Symptoms ---
    ModelFieldSpec(
        api_name="complaint_text",
        model_column="Chief_complain",
        section="symptoms",
        value_type="text",
        required=True,
        ask_in_chat=True,
        label="Main complaint",
        description="Short description of the patient's main symptom or reason for the visit.",
        question="Please describe your main symptom.",
        aliases=("symptom", "complaint", "chief complaint", "main symptom", "main complaint"),
    ),
    ModelFieldSpec(
        api_name="injury",
        model_column="Injury",
        section="symptoms",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Injury",
        description="Whether this visit is related to an injury.",
        question="Is your visit related to an injury?",
        aliases=("injury",),
    ),
    ModelFieldSpec(
        api_name="pain",
        model_column="Pain",
        section="symptoms",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Pain",
        description="Whether the patient is currently experiencing pain.",
        question="Are you currently in pain?",
        aliases=("pain", "pain indicator", "pain category"),
    ),
    ModelFieldSpec(
        api_name="pain_score",
        model_column="NRS_pain",
        section="symptoms",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Pain score",
        description="Numeric pain rating (NRS), if known.",
        question="What is your pain score (enter a number, or type skip)?",
        unit="NRS",
        allow_unknown=True,
        aliases=("pain score", "nrs", "nrs pain"),
    ),
    ModelFieldSpec(
        api_name="mental_status",
        model_column="Mental",
        section="symptoms",
        value_type="category",
        required=True,
        ask_in_chat=True,
        label="Mental status",
        description="Current level of alertness.",
        question="How alert are you right now?",
        aliases=("mental", "mental status"),
    ),
    # --- Vital signs (all optional; missing values handled by pipeline imputer) ---
    ModelFieldSpec(
        api_name="systolic_bp",
        model_column="SBP",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Systolic blood pressure",
        description="Top blood pressure number, if available.",
        question="What is your systolic blood pressure (top number, in mmHg)? (or type skip)",
        unit="mmHg",
        allow_unknown=True,
        aliases=("sbp", "systolic", "systolic bp", "systolic blood pressure"),
    ),
    ModelFieldSpec(
        api_name="diastolic_bp",
        model_column="DBP",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Diastolic blood pressure",
        description="Bottom blood pressure number, if available.",
        question="What is your diastolic blood pressure (bottom number, in mmHg)? (or type skip)",
        unit="mmHg",
        allow_unknown=True,
        aliases=("dbp", "diastolic", "diastolic bp", "diastolic blood pressure"),
    ),
    ModelFieldSpec(
        api_name="heart_rate",
        model_column="HR",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Heart rate",
        description="Heart rate, if available.",
        question="What is your heart rate (beats per minute)? (or type skip)",
        unit="bpm",
        allow_unknown=True,
        aliases=("hr", "pulse", "heart rate"),
    ),
    ModelFieldSpec(
        api_name="respiratory_rate",
        model_column="RR",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Breathing rate",
        description="Breathing rate, if available.",
        question="What is your breathing rate (breaths per minute)? (or type skip)",
        unit="breaths/min",
        allow_unknown=True,
        aliases=("rr", "breathing", "breathing rate", "respiratory rate"),
    ),
    ModelFieldSpec(
        api_name="temperature",
        model_column="BT",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Body temperature",
        description="Body temperature in degrees Celsius, if available.",
        question="What is your body temperature (in °C)? (or type skip)",
        unit="°C",
        allow_unknown=True,
        aliases=("bt", "temp", "temperature", "body temperature"),
    ),
    ModelFieldSpec(
        api_name="oxygen_saturation",
        model_column="Saturation",
        section="vitals",
        value_type="number",
        required=False,
        ask_in_chat=True,
        label="Oxygen saturation",
        description="Oxygen saturation percentage, if available.",
        question="What is your oxygen saturation (%)? (or type skip)",
        unit="%",
        allow_unknown=True,
        aliases=("spo2", "o2", "oxygen", "saturation", "oxygen saturation"),
    ),
    # --- Hospital context (staff / app settings only) ---
    ModelFieldSpec(
        api_name="group",
        model_column="Group",
        section="hospital",
        value_type="category",
        required=True,
        ask_in_chat=False,
        label="Hospital group",
        description="Emergency department setting (staff/app configuration).",
        question="Which emergency department is this?",
        aliases=("group", "care site", "hospital", "emergency department", "ed"),
    ),
    ModelFieldSpec(
        api_name="patients_per_hour",
        model_column="Patients number per hour",
        section="hospital",
        value_type="number",
        required=False,
        ask_in_chat=False,
        label="Patients per hour",
        description="Optional emergency department arrivals per hour (staff setting).",
        question="How many patients per hour?",
        unit="patients/hour",
        allow_unknown=True,
        aliases=("patients per hour", "patients_per_hour"),
    ),
)

FIELDS_BY_NAME: dict[str, ModelFieldSpec] = {spec.api_name: spec for spec in MODEL_FIELDS}
CHAT_FIELD_ORDER: tuple[str, ...] = (
    "complaint_text",
    "age",
    "sex",
    "group",
    "arrival_type",
    "injury",
    "mental_status",
    "pain",
    "pain_score",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "respiratory_rate",
    "temperature",
    "oxygen_saturation",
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
    pairs = VERIFIED_CATEGORY_CHOICES.get(api_name, ())
    return {code: label for code, label in pairs}


def get_verified_choices(api_name: str, allowed_values: list[Any] | None) -> list[tuple[str, str]]:
    """Return ordered [(code, label), ...] ONLY when every allowed model code is mapped."""
    if not allowed_values:
        return []
    configured = VERIFIED_CATEGORY_CHOICES.get(api_name)
    if not configured:
        return []
    allowed_set = {str(v) for v in allowed_values}
    configured_codes = {code for code, _ in configured}
    if not allowed_set.issubset(configured_codes):
        return []
    return [(code, label) for code, label in configured if code in allowed_set]


def format_verified_choices(choices: list[tuple[str, str]]) -> str:
    """Format answer choices cleanly using only human-readable labels."""
    return "\n".join(f"- {label}" for _, label in choices)


def match_verified_choice(raw_value: str, choices: list[tuple[str, str]]) -> str | None:
    """Match a displayed label or exact model code and return the exact model code."""
    cleaned = raw_value.strip().lower()
    for code, label in choices:
        if cleaned == label.lower() or cleaned == code.lower():
            return code
    return None
