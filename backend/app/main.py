import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.chat_service import ChatService
from app.config import settings
from app.ollama_client import OllamaFormatter
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PublicConfigResponse,
    TriageRequest,
    TriageResponse,
)
from app.triage_service import ModelNotReadyError, TriageService, TriageValidationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("triage_api")

app = FastAPI(
    title="Telehealth Triage Bot API",
    description="Educational prototype backend for KTAS-based triage urgency estimation.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

triage_service = TriageService(settings.model_path)
ollama_formatter = OllamaFormatter(settings)
chat_service = ChatService(
    triage_service,
    ollama_formatter,
    session_ttl_seconds=settings.chat_session_ttl_seconds,
    max_sessions=settings.chat_max_sessions,
)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return short, direct validation errors without technical details or input values."""
    messages: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
        field_name = loc_parts[-1] if loc_parts else ""
        err_type = err.get("type", "")
        if err_type == "missing":
            if field_name == "complaint_text":
                messages.append("Please describe your main symptom.")
            elif field_name == "age":
                messages.append("What is your age?")
            else:
                label = field_name.replace("_", " ") if field_name else "value"
                messages.append(f"Please enter your {label}.")
        elif err_type == "extra_forbidden":
            messages.append("I couldn't read some of those fields. Please try again.")
        else:
            raw_msg = err.get("msg", "I couldn't read that value. Please try again.")
            messages.append(raw_msg.removeprefix("Value error, "))

    summary = " ".join(dict.fromkeys(messages[:2])) if messages else "I couldn't read that value. Please try again."
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": summary},
    )


@app.exception_handler(TriageValidationError)
async def handle_triage_validation_error(
    _request: Request, exc: TriageValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": str(exc)},
    )


@app.exception_handler(ModelNotReadyError)
async def handle_model_not_ready_error(
    _request: Request, exc: ModelNotReadyError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": str(exc)},
    )


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    classifier_ready = triage_service.is_ready
    return HealthResponse(
        status="ok" if classifier_ready else "degraded",
        backend_ready=True,
        classifier_ready=classifier_ready,
        classifier_message=triage_service.status_message,
        ollama_enabled=settings.ollama_enabled,
    )


@app.get("/api/config", response_model=PublicConfigResponse)
async def public_config() -> PublicConfigResponse:
    return PublicConfigResponse(
        classifier_ready=triage_service.is_ready,
        classifier_message=triage_service.status_message,
        disclaimer="Not for clinical decisions.",
        urgency_levels=["Low", "Medium", "High"],
        fields=triage_service.get_public_field_configs(),
        commands=["/clear", "/help"],
    )


@app.post("/api/triage", response_model=TriageResponse)
async def triage(payload: TriageRequest) -> TriageResponse:
    prediction = triage_service.predict(payload)
    explanation, formatted_by_ollama = await ollama_formatter.format_explanation(
        prediction.urgency, prediction.factors, prediction.imputed_fields
    )
    logger.info("Triage request completed (urgency=%s).", prediction.urgency)
    return TriageResponse(
        urgency=prediction.urgency,
        explanation=explanation,
        guidance=prediction.guidance,
        factors=prediction.factors,
        confidence=prediction.confidence,
        confidence_is_calibrated=prediction.confidence_is_calibrated,
        formatted_by_ollama=formatted_by_ollama,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    reply, cleared, choices, triage_result = await chat_service.handle_message(
        payload.session_id, payload.message
    )
    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        cleared=cleared,
        choices=choices,
        triage=triage_result,
    )
