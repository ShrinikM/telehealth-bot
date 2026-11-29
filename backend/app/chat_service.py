from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

from pydantic import ValidationError

from app.ollama_client import OllamaFormatter
from app.schemas import TriageRequest, TriageResponse
from app.triage_service import ModelNotReadyError, TriageService, TriageValidationError

FIELD_PROMPTS: list[tuple[str, str, str]] = [
    ("complaint_text", "text", "Briefly describe the main complaint or symptom."),
    ("age", "number", "What is the patient's age?"),
    ("sex", "category", "What is the patient's sex?"),
    ("arrival_type", "category", "What is the arrival type?"),
    ("injury", "category", "Is this related to an injury?"),
    ("systolic_bp", "number", "What is the systolic blood pressure?"),
    ("diastolic_bp", "number", "What is the diastolic blood pressure?"),
    ("heart_rate", "number", "What is the heart rate?"),
    ("respiratory_rate", "number", "What is the breathing (respiratory) rate?"),
    ("temperature", "number", "What is the body temperature?"),
    ("oxygen_saturation", "number", "What is the oxygen saturation?"),
    ("pain_score", "number", "What is the pain score?"),
    ("mental_status", "category", "What is the mental status?"),
]

FIELD_ORDER = [name for name, _, _ in FIELD_PROMPTS]
FIELD_TYPES = {name: kind for name, kind, _ in FIELD_PROMPTS}
FIELD_QUESTIONS = {name: prompt for name, _, prompt in FIELD_PROMPTS}

KV_PATTERN = re.compile(r"([a-zA-Z_]+)\s*[:=]\s*([^,\n;]+)")


@dataclass
class ChatSession:
    collected: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.monotonic)


class ChatService:
    def __init__(
        self,
        triage_service: TriageService,
        ollama_formatter: OllamaFormatter,
        *,
        session_ttl_seconds: int = 1800,
        max_sessions: int = 200,
    ) -> None:
        self._triage_service = triage_service
        self._ollama = ollama_formatter
        self._ttl = session_ttl_seconds
        self._max_sessions = max_sessions
        self._sessions: dict[str, ChatSession] = {}

    def _prune_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session.updated_at > self._ttl
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

        if len(self._sessions) > self._max_sessions:
            oldest = sorted(self._sessions.items(), key=lambda item: item[1].updated_at)
            for sid, _ in oldest[: len(self._sessions) - self._max_sessions]:
                self._sessions.pop(sid, None)

    def _get_session(self, session_id: str) -> ChatSession:
        self._prune_sessions()
        session = self._sessions.get(session_id)
        if session is None:
            session = ChatSession()
            self._sessions[session_id] = session
        session.updated_at = time.monotonic()
        return session

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _next_missing_field(self, session: ChatSession) -> str | None:
        for field_name in FIELD_ORDER:
            if field_name not in session.collected:
                return field_name
        return None

    def _prompt_for_field(self, field_name: str) -> str:
        question = FIELD_QUESTIONS[field_name]
        allowed = self._triage_service.allowed_categories.get(field_name)
        if allowed:
            options = ", ".join(str(v) for v in allowed)
            return f"{question} (Allowed: {options})"
        return question

    def _coerce_value(self, field_name: str, raw: Any) -> Any:
        kind = FIELD_TYPES[field_name]
        if kind == "number":
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
            if isinstance(raw, str):
                try:
                    return float(raw.strip())
                except ValueError as exc:
                    raise ValueError(f"{field_name} must be a valid number.") from exc
            raise ValueError(f"{field_name} must be a valid number.")

        if kind == "category":
            allowed = self._triage_service.allowed_categories.get(field_name)
            if isinstance(raw, int) and not isinstance(raw, bool):
                if allowed and raw not in allowed and str(raw) in allowed:
                    return str(raw)
                return raw
            if isinstance(raw, str):
                cleaned = raw.strip()
                if not cleaned:
                    raise ValueError(f"{field_name} cannot be empty.")
                if allowed:
                    if cleaned in allowed:
                        return cleaned
                    if re.fullmatch(r"-?\d+", cleaned) and int(cleaned) in allowed:
                        return int(cleaned)
                    options = ", ".join(str(v) for v in allowed)
                    raise TriageValidationError(
                        f"Unsupported value for {field_name}. Allowed values: {options}."
                    )
                if re.fullmatch(r"-?\d+", cleaned):
                    return int(cleaned)
                return cleaned
            raise ValueError(f"{field_name} must be text or an integer code.")

        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{field_name} cannot be empty.")
        return raw.strip()

    def _parse_structured_input(self, message: str) -> dict[str, Any] | None:
        stripped = message.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TriageValidationError(
                    "Invalid JSON format. Please check your syntax or answer one question at a time."
                ) from exc
            if not isinstance(parsed, dict):
                raise TriageValidationError("JSON input must be an object with patient fields.")
            unknown = [k for k in parsed if k not in FIELD_TYPES]
            if unknown:
                raise TriageValidationError(
                    f"Unsupported field(s): {', '.join(unknown)}."
                )
            return parsed

        matches = KV_PATTERN.findall(stripped)
        if matches:
            known_matches = [
                (k.strip().lower(), v.strip())
                for k, v in matches
                if k.strip().lower() in FIELD_TYPES
            ]
            if known_matches:
                unknown_keys = [
                    k for k, _ in matches if k.strip().lower() not in FIELD_TYPES
                ]
                if unknown_keys:
                    raise TriageValidationError(
                        f"Unsupported field(s): {', '.join(unknown_keys)}."
                    )
                return dict(known_matches)

        return None

    async def handle_message(
        self, session_id: str, message: str
    ) -> tuple[str, bool, TriageResponse | None]:
        """Return (reply_text, cleared, optional_triage_response)."""
        normalized = message.strip().lower()

        if normalized == "/clear":
            self.clear_session(session_id)
            return (
                "Conversation cleared. Enter a complaint or patient details to start a new triage check.",
                True,
                None,
            )

        if normalized == "/help":
            fields_list = ", ".join(FIELD_ORDER)
            return (
                f"To estimate triage urgency, answer the prompts or send key=value pairs "
                f"(or JSON) with: {fields_list}. Type /clear to reset.",
                False,
                None,
            )

        if not self._triage_service.is_ready:
            return (
                "The triage classifier model is not loaded yet, so I cannot estimate urgency right now. "
                "Export the fitted pipeline from Triage_classifier.ipynb and restart the backend.",
                False,
                None,
            )

        session = self._get_session(session_id)

        try:
            structured = self._parse_structured_input(message)
            if structured is not None:
                for key, raw_val in structured.items():
                    session.collected[key] = self._coerce_value(key, raw_val)
            else:
                next_field = self._next_missing_field(session)
                if next_field is not None:
                    session.collected[next_field] = self._coerce_value(next_field, message)
        except (ValueError, TriageValidationError) as exc:
            return (str(exc), False, None)

        remaining = self._next_missing_field(session)
        if remaining is not None:
            return (self._prompt_for_field(remaining), False, None)

        try:
            triage_request = TriageRequest(**session.collected)
            prediction = self._triage_service.predict(triage_request)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            field_loc = ".".join(str(part) for part in first_error.get("loc", []))
            msg = first_error.get("msg", "Invalid input.")
            if field_loc in session.collected:
                session.collected.pop(field_loc, None)
            return (f"Invalid value for {field_loc}: {msg}", False, None)
        except TriageValidationError as exc:
            return (f"{exc} Type /clear to start over.", False, None)
        except ModelNotReadyError as exc:
            return (str(exc), False, None)

        explanation, formatted_by_ollama = await self._ollama.format_explanation(
            prediction.urgency
        )
        triage_response = TriageResponse(
            urgency=prediction.urgency,
            explanation=explanation,
            guidance=prediction.guidance,
            confidence=prediction.confidence,
            confidence_is_calibrated=prediction.confidence_is_calibrated,
            formatted_by_ollama=formatted_by_ollama,
        )

        # Reset collected fields after completing a triage estimate so the next
        # message starts a fresh intake without storing history.
        session.collected.clear()
        return (explanation, False, triage_response)
