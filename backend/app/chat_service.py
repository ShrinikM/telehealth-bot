from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Any

from pydantic import ValidationError

from app.model_schema import (
    CHAT_FIELD_ORDER,
    FIELDS_BY_NAME,
    OPTIONAL_FIELD_NAMES,
    field_label,
    format_verified_choices,
    get_verified_choices,
    get_verified_labels,
    match_verified_choice,
    resolve_field_alias,
)
from app.ollama_client import OllamaFormatter
from app.schemas import PublicChoice, TriageRequest, TriageResponse
from app.triage_service import ModelNotReadyError, TriageService, TriageValidationError

logger = logging.getLogger(__name__)

SKIP_WORDS = {"skip", "unknown", "idk", "don't know", "dont know", "none", "n/a", "na", "-"}
CONFIRM_WORDS = {"confirm", "yes", "y", "run", "estimate", "ok"}
GREETING_WORDS = {"hi", "hello", "hey", "start", "help", "?", "what can you do", "what do i do"}

KV_PATTERN = re.compile(r"([a-zA-Z_]+)\s*[:=]\s*([^,\n;]+)")
CHANGE_PATTERN = re.compile(r"^(?:change|edit|update)\s+(.+)$", re.IGNORECASE)

# Conservative numeric extractors for clearly stated values in direct messages.
# Category codes, diagnoses, and unstated vitals are never inferred.
DIRECT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("age", re.compile(r"\b(?:age(?:\s+is)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:years?\s*old|y/o|yo))\b", re.IGNORECASE)),
    ("pain_score", re.compile(r"\b(?:pain\s*(?:score|level|rating)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)|pain\s*(\d+(?:\.\d+)?)\s*/\s*10)\b", re.IGNORECASE)),
    ("heart_rate", re.compile(r"\b(?:heart\s*rate|hr|pulse)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)),
    ("respiratory_rate", re.compile(r"\b(?:breathing\s*rate|respiratory\s*rate|rr)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)),
    ("temperature", re.compile(r"\b(?:temp|temperature)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)),
    ("oxygen_saturation", re.compile(r"\b(?:oxygen(?:\s*saturation)?|spo2|o2|saturation)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)),
]
BP_PATTERN = re.compile(r"\b(?:bp|blood\s*pressure)\s*(?:is|of)?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)

CHOICES_UNAVAILABLE_MSG = "Answer choices couldn't load. Please try again."


@dataclass
class ChatSession:
    collected: dict[str, Any] = field(default_factory=dict)
    awaiting_confirmation: bool = False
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
        for field_name in CHAT_FIELD_ORDER:
            if field_name not in session.collected:
                return field_name
        return None

    def _verified_choices_for(self, field_name: str) -> list[tuple[str, str]]:
        allowed = self._triage_service.allowed_categories.get(field_name)
        return get_verified_choices(field_name, allowed)

    def _prompt_for_field(self, field_name: str) -> tuple[str, list[PublicChoice]]:
        spec = FIELDS_BY_NAME[field_name]
        if spec.value_type != "category":
            return spec.question, []

        verified_pairs = self._verified_choices_for(field_name)
        if not verified_pairs:
            logger.warning(
                "Missing verified category labels for field '%s'; withholding raw codes.",
                field_name,
            )
            return f"{spec.question}\n{CHOICES_UNAVAILABLE_MSG}", []

        public_choices = [PublicChoice(value=code, label=lbl) for code, lbl in verified_pairs]
        return f"{spec.question}\nSelect an option below:", public_choices

    def _format_value_for_display(self, field_name: str, value: Any) -> str:
        if value is None:
            return "Not provided"
        spec = FIELDS_BY_NAME[field_name]
        verified = get_verified_labels(field_name)
        label = verified.get(str(value))
        if label:
            return label
        if spec.unit and spec.value_type == "number":
            return f"{value} {spec.unit}"
        return str(value)

    def _format_confirmation(self, session: ChatSession) -> str:
        lines = ["Please review your details before I run the estimate:"]
        for field_name in CHAT_FIELD_ORDER:
            spec = FIELDS_BY_NAME[field_name]
            display_val = self._format_value_for_display(field_name, session.collected.get(field_name))
            lines.append(f"- {spec.label}: {display_val}")
        lines.append(
            "\nReply 'confirm' to run the estimate, 'change <field> <value>' to edit an answer, or '/clear' to start over."
        )
        return "\n".join(lines)

    def _coerce_value(self, field_name: str, raw: Any) -> Any:
        spec = FIELDS_BY_NAME[field_name]
        label = field_label(field_name)
        is_optional = field_name in OPTIONAL_FIELD_NAMES

        if raw is None:
            if is_optional:
                return None
            raise ValueError(spec.question)

        if isinstance(raw, str) and raw.strip().lower() in SKIP_WORDS:
            if is_optional:
                return None
            raise ValueError(spec.question)

        if spec.value_type == "number":
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
            if isinstance(raw, str):
                try:
                    return float(raw.strip())
                except ValueError as exc:
                    raise ValueError(f"Enter a number for {label}.") from exc
            raise ValueError(f"Enter a number for {label}.")

        if spec.value_type == "category":
            verified_pairs = self._verified_choices_for(field_name)
            if not verified_pairs:
                logger.warning(
                    "Cannot accept chat answer for '%s' without verified category labels.",
                    field_name,
                )
                raise TriageValidationError(CHOICES_UNAVAILABLE_MSG)

            if isinstance(raw, bool):
                raise TriageValidationError(
                    f"Please choose one of the listed options.\n{format_verified_choices(verified_pairs)}"
                )
            matched_code = match_verified_choice(str(raw), verified_pairs)
            if matched_code is None:
                raise TriageValidationError(
                    f"Please choose one of the listed options.\n{format_verified_choices(verified_pairs)}"
                )
            return matched_code

        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(spec.question)
        return raw.strip()

    def _parse_change_command(self, message: str) -> tuple[str, str] | None:
        match = CHANGE_PATTERN.match(message.strip())
        if not match:
            return None
        rest = match.group(1).strip()
        if not rest:
            raise TriageValidationError(
                "To edit an answer, type 'change <field> <value>', for example: change age 45."
            )

        tokens = rest.split()
        for split_idx in range(min(3, len(tokens)), 0, -1):
            candidate_name = " ".join(tokens[:split_idx]).rstrip(":=")
            resolved = resolve_field_alias(candidate_name)
            if resolved:
                new_value = " ".join(tokens[split_idx:]).lstrip(":= ").strip()
                if not new_value:
                    raise TriageValidationError(
                        f"Enter the new value after '{candidate_name}'."
                    )
                return resolved, new_value

        raise TriageValidationError(
            "I couldn't match that field name. Example: 'change age 45' or 'change oxygen saturation skip'."
        )

    def _parse_structured_input(self, message: str) -> dict[str, Any] | None:
        stripped = message.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TriageValidationError(
                    "I couldn't read that value. Please try again."
                ) from exc
            if not isinstance(parsed, dict):
                raise TriageValidationError(
                    "I couldn't read that value. Please try again."
                )
            unknown = [k for k in parsed if k not in FIELDS_BY_NAME]
            if unknown:
                raise TriageValidationError(
                    "I couldn't read some of those fields. Please try again."
                )
            return parsed

        matches = KV_PATTERN.findall(stripped)
        if matches:
            known_matches: list[tuple[str, str]] = []
            unknown_keys: list[str] = []
            for key, value in matches:
                resolved = resolve_field_alias(key)
                if resolved:
                    known_matches.append((resolved, value.strip()))
                else:
                    unknown_keys.append(key)
            if known_matches:
                if unknown_keys:
                    raise TriageValidationError(
                        "I couldn't read some of those fields. Please try again."
                    )
                return dict(known_matches)

        return None

    def _extract_direct_fields(self, message: str) -> dict[str, Any]:
        """Extract only clearly stated numeric fields and symptom text from a direct message."""
        extracted: dict[str, Any] = {}
        remaining_text = message

        bp_match = BP_PATTERN.search(message)
        if bp_match:
            extracted["systolic_bp"] = float(bp_match.group(1))
            extracted["diastolic_bp"] = float(bp_match.group(2))
            remaining_text = remaining_text.replace(bp_match.group(0), " ")

        for field_name, pattern in DIRECT_PATTERNS:
            match = pattern.search(message)
            if match:
                val = next((g for g in match.groups() if g is not None), None)
                if val is not None:
                    extracted[field_name] = float(val)
                    remaining_text = remaining_text.replace(match.group(0), " ")

        cleaned_remaining = re.sub(r"[\s,;.]+", " ", remaining_text).strip()
        if cleaned_remaining and re.search(r"[a-zA-Z]{2,}", cleaned_remaining):
            extracted["complaint_text"] = message.strip()

        return extracted

    async def _run_triage(
        self, session: ChatSession
    ) -> tuple[str, bool, list[PublicChoice], TriageResponse | None]:
        try:
            triage_request = TriageRequest(**session.collected)
            prediction = self._triage_service.predict(triage_request)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            field_loc = ".".join(str(part) for part in first_error.get("loc", []))
            raw_msg = first_error.get("msg", "I couldn't read that value. Please try again.")
            msg = raw_msg.removeprefix("Value error, ")
            session.awaiting_confirmation = False
            if field_loc in session.collected:
                session.collected.pop(field_loc, None)
            return (msg, False, [], None)
        except TriageValidationError as exc:
            session.awaiting_confirmation = False
            return (str(exc), False, [], None)
        except ModelNotReadyError:
            return (
                "The triage classifier is currently unavailable, so I cannot provide an estimate right now.",
                False,
                [],
                None,
            )

        explanation, formatted_by_ollama = await self._ollama.format_explanation(
            prediction.urgency, prediction.factors, prediction.imputed_fields
        )
        triage_response = TriageResponse(
            urgency=prediction.urgency,
            explanation=explanation,
            guidance=prediction.guidance,
            factors=prediction.factors,
            confidence=prediction.confidence,
            confidence_is_calibrated=prediction.confidence_is_calibrated,
            formatted_by_ollama=formatted_by_ollama,
        )

        reply = (
            f"Estimated urgency: {prediction.urgency}\n"
            f"Summary: {explanation}\n"
            f"Next step: {prediction.guidance}"
        )

        session.collected.clear()
        session.awaiting_confirmation = False
        return (reply, False, [], triage_response)

    async def handle_message(
        self, session_id: str, message: str
    ) -> tuple[str, bool, list[PublicChoice], TriageResponse | None]:
        """Return (reply_text, cleared, current_choices, optional_triage_response)."""
        normalized = message.strip().lower()

        if normalized == "/clear":
            self.clear_session(session_id)
            return (
                "Conversation cleared. Please describe your main symptom to start a new estimate.",
                True,
                [],
                None,
            )

        if normalized == "/help":
            return (
                "To estimate urgency, describe your main symptom or answer each question. "
                "You can type 'skip' for vital signs you do not know, type 'change <field> <value>' "
                "to correct an earlier answer, or type '/clear' to start over.",
                False,
                [],
                None,
            )

        if not self._triage_service.is_ready:
            return (
                "The triage classifier is currently unavailable, so I cannot provide an estimate right now.",
                False,
                [],
                None,
            )

        session = self._get_session(session_id)

        try:
            change_cmd = self._parse_change_command(message)
            if change_cmd is not None:
                field_name, raw_val = change_cmd
                session.collected[field_name] = self._coerce_value(field_name, raw_val)
                if session.awaiting_confirmation or self._next_missing_field(session) is None:
                    session.awaiting_confirmation = True
                    return (
                        f"Updated {FIELDS_BY_NAME[field_name].label}.\n\n{self._format_confirmation(session)}",
                        False,
                        [],
                        None,
                    )
                next_field = self._next_missing_field(session)
                next_q, choices = self._prompt_for_field(next_field)  # type: ignore[arg-type]
                return (f"Updated {FIELDS_BY_NAME[field_name].label}.\n{next_q}", False, choices, None)
        except (ValueError, TriageValidationError) as exc:
            return (str(exc), False, [], None)

        if session.awaiting_confirmation:
            if normalized in CONFIRM_WORDS:
                return await self._run_triage(session)
            try:
                structured = self._parse_structured_input(message)
                if structured is not None:
                    for key, raw_val in structured.items():
                        session.collected[key] = self._coerce_value(key, raw_val)
                    return (self._format_confirmation(session), False, [], None)
            except (ValueError, TriageValidationError) as exc:
                return (str(exc), False, [], None)

            return (
                "Reply 'confirm' to run the estimate, 'change <field> <value>' to edit an answer, or '/clear' to start over.",
                False,
                [],
                None,
            )

        if not session.collected and normalized.rstrip("!?., ") in GREETING_WORDS:
            return (
                "To estimate triage urgency, I need your main symptom, age, basic visit details, "
                "and any vital signs you know (vitals are optional).\nPlease describe your main symptom.",
                False,
                [],
                None,
            )

        acknowledged: list[str] = []
        current_field = self._next_missing_field(session)
        try:
            structured = self._parse_structured_input(message)
            if structured is not None:
                for key, raw_val in structured.items():
                    session.collected[key] = self._coerce_value(key, raw_val)
            elif not session.collected:
                extracted = self._extract_direct_fields(message)
                if not extracted:
                    return (
                        "I couldn't map that message to the required inputs. To estimate urgency, "
                        "please describe your main symptom (you can also include your age or vitals).",
                        False,
                        [],
                        None,
                    )
                for key, raw_val in extracted.items():
                    session.collected[key] = self._coerce_value(key, raw_val)
                    if key != "complaint_text":
                        acknowledged.append(
                            f"{FIELDS_BY_NAME[key].label}: {self._format_value_for_display(key, session.collected[key])}"
                        )
            elif current_field is not None:
                session.collected[current_field] = self._coerce_value(current_field, message)
        except (ValueError, TriageValidationError) as exc:
            retry_choices = (
                [PublicChoice(value=c, label=l) for c, l in self._verified_choices_for(current_field)]
                if current_field and FIELDS_BY_NAME[current_field].value_type == "category"
                else []
            )
            return (str(exc), False, retry_choices, None)

        remaining = self._next_missing_field(session)
        if remaining is not None:
            next_prompt, choices = self._prompt_for_field(remaining)
            if acknowledged:
                noted = ", ".join(acknowledged)
                return (f"Noted ({noted}).\n{next_prompt}", False, choices, None)
            return (next_prompt, False, choices, None)

        session.awaiting_confirmation = True
        return (self._format_confirmation(session), False, [], None)
