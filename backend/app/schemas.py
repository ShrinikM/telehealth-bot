import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.guidance import UrgencyLevel

MAX_COMPLAINT_LENGTH = 1000
MAX_CHAT_MESSAGE_LENGTH = 1000
MAX_CATEGORY_LENGTH = 100


def _ensure_finite_number(value: Any, field_name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric value.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be a finite number.")
    if allow_zero and num < 0:
        raise ValueError(f"{field_name} must be 0 or greater.")
    if not allow_zero and num <= 0:
        raise ValueError(f"{field_name} must be greater than 0.")
    return num


def _ensure_category(value: Any, field_name: str) -> str | int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a valid category string or code.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} cannot be empty.")
        if len(cleaned) > MAX_CATEGORY_LENGTH:
            raise ValueError(f"{field_name} exceeds maximum length of {MAX_CATEGORY_LENGTH}.")
        return cleaned
    raise ValueError(f"{field_name} must be a valid category string or integer code.")


class TriageRequest(BaseModel):
    """Structured triage input matching the KTAS features described in project context.

    Assumptions (because Triage_classifier.ipynb and the KTAS data dictionary are not
    present in this repository):
    - No clinical min/max bounds are invented here; only basic structural checks
      (finite numbers, non-empty strings, max text length) are enforced by default.
    - Exact categorical values, numeric bounds, and column names from the notebook are
      enforced against the exported model bundle when loaded.
    """

    model_config = ConfigDict(extra="forbid")

    age: float
    sex: str | int
    arrival_type: str | int
    injury: str | int
    systolic_bp: float
    diastolic_bp: float
    heart_rate: float
    respiratory_rate: float
    temperature: float
    oxygen_saturation: float
    pain_score: float
    mental_status: str | int
    complaint_text: str = Field(..., min_length=1, max_length=MAX_COMPLAINT_LENGTH)

    @field_validator("age", "pain_score", mode="before")
    @classmethod
    def validate_non_negative(cls, value: Any, info: Any) -> float:
        return _ensure_finite_number(value, info.field_name, allow_zero=True)

    @field_validator(
        "systolic_bp",
        "diastolic_bp",
        "heart_rate",
        "respiratory_rate",
        "temperature",
        "oxygen_saturation",
        mode="before",
    )
    @classmethod
    def validate_positive_vitals(cls, value: Any, info: Any) -> float:
        return _ensure_finite_number(value, info.field_name, allow_zero=False)

    @field_validator("sex", "arrival_type", "injury", "mental_status", mode="before")
    @classmethod
    def validate_categorical(cls, value: Any, info: Any) -> str | int:
        return _ensure_category(value, info.field_name)

    @field_validator("complaint_text", mode="before")
    @classmethod
    def validate_complaint_text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("complaint_text must be text.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("complaint_text cannot be empty.")
        if len(cleaned) > MAX_COMPLAINT_LENGTH:
            raise ValueError(
                f"complaint_text must be at most {MAX_COMPLAINT_LENGTH} characters."
            )
        return cleaned


class TriageResponse(BaseModel):
    urgency: UrgencyLevel
    explanation: str
    guidance: str
    confidence: float | None = None
    confidence_is_calibrated: bool = False
    formatted_by_ollama: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend_ready: bool
    classifier_ready: bool
    classifier_message: str
    ollama_enabled: bool


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)

    @field_validator("session_id", "message", mode="before")
    @classmethod
    def strip_required_text(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{info.field_name} must be text.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be empty.")
        return cleaned


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    cleared: bool = False
    triage: TriageResponse | None = None
