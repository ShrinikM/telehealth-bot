import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.guidance import UrgencyLevel
from app.model_schema import FieldSection, ValueType, field_label

MAX_COMPLAINT_LENGTH = 1000
MAX_CHAT_MESSAGE_LENGTH = 1000
MAX_CATEGORY_LENGTH = 100


def _parse_optional_number(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return _parse_required_number(value, field_name)


def _parse_required_number(value: Any, field_name: str) -> float:
    label = field_label(field_name)
    if isinstance(value, bool):
        raise ValueError(f"Enter a number for {label}.")
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"Enter a number for {label}.") from exc
    else:
        raise ValueError(f"Enter a number for {label}.")

    if not math.isfinite(num):
        raise ValueError(f"Enter a valid number for {label}.")
    return num


def _parse_category(value: Any, field_name: str) -> str | int:
    label = field_label(field_name)
    if value is None:
        raise ValueError(f"Please enter your {label}.")
    if isinstance(value, bool):
        raise ValueError(f"I couldn't read that value for {label}. Please try again.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"Please enter a value for {label}.")
        if len(cleaned) > MAX_CATEGORY_LENGTH:
            raise ValueError(f"That value for {label} is too long. Please try again.")
        return cleaned
    raise ValueError(f"I couldn't read that value for {label}. Please try again.")


class TriageRequest(BaseModel):
    """Structured triage input matching the trained KTAS pipeline.

    Optional numeric features (vital signs and patients_per_hour) default to None and
    are passed as np.nan so the pipeline's fitted SimpleImputer handles them.
    """

    model_config = ConfigDict(extra="forbid")

    age: float
    sex: str | int
    arrival_type: str | int
    injury: str | int
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    heart_rate: float | None = None
    respiratory_rate: float | None = None
    temperature: float | None = None
    oxygen_saturation: float | None = None
    pain_score: float | None = None
    mental_status: str | int
    patients_per_hour: float | None = None
    group: str | int
    pain: str | int
    complaint_text: str = Field(..., min_length=1, max_length=MAX_COMPLAINT_LENGTH)

    @field_validator("age", mode="before")
    @classmethod
    def validate_required_numbers(cls, value: Any, info: Any) -> float:
        return _parse_required_number(value, info.field_name)

    @field_validator(
        "systolic_bp",
        "diastolic_bp",
        "heart_rate",
        "respiratory_rate",
        "temperature",
        "oxygen_saturation",
        "pain_score",
        "patients_per_hour",
        mode="before",
    )
    @classmethod
    def validate_optional_vitals(cls, value: Any, info: Any) -> float | None:
        return _parse_optional_number(value, info.field_name)

    @field_validator(
        "sex", "arrival_type", "injury", "mental_status", "group", "pain", mode="before"
    )
    @classmethod
    def validate_categorical(cls, value: Any, info: Any) -> str | int:
        return _parse_category(value, info.field_name)

    @field_validator("pain", mode="after")
    @classmethod
    def validate_pain_code(cls, value: str | int) -> str:
        code = str(value).strip()
        if code not in ("0", "1"):
            raise ValueError("Pain must be '0' (No pain) or '1' (Pain).")
        return code

    @field_validator("complaint_text", mode="before")
    @classmethod
    def validate_complaint_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Please describe your main symptom.")
        cleaned = value.strip()
        if len(cleaned) > MAX_COMPLAINT_LENGTH:
            raise ValueError("Please keep your symptom description shorter.")
        return cleaned


class PredictionFactor(BaseModel):
    field: str
    label: str
    value: str
    direction: Literal["toward", "away"] = "toward"


class TriageResponse(BaseModel):
    urgency: UrgencyLevel
    explanation: str
    guidance: str
    factors: list[PredictionFactor] = Field(default_factory=list)
    confidence: float | None = None
    confidence_is_calibrated: bool = False
    formatted_by_ollama: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend_ready: bool
    classifier_ready: bool
    classifier_message: str
    ollama_enabled: bool


class PublicChoice(BaseModel):
    value: str
    label: str


class PublicFieldConfig(BaseModel):
    name: str
    section: FieldSection
    label: str
    description: str
    question: str
    unit: str | None = None
    helper_text: str | None = None
    allow_unknown: bool = False
    value_type: ValueType
    required: bool
    ask_in_chat: bool
    choices: list[PublicChoice] = Field(default_factory=list)
    choices_available: bool = True


class PublicConfigResponse(BaseModel):
    classifier_ready: bool
    classifier_message: str
    disclaimer: str
    urgency_levels: list[UrgencyLevel]
    fields: list[PublicFieldConfig]
    commands: list[str]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)

    @field_validator("session_id", "message", mode="before")
    @classmethod
    def strip_required_text(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Please enter a message.")
        return value.strip()


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    cleared: bool = False
    choices: list[PublicChoice] = Field(default_factory=list)
    triage: TriageResponse | None = None
