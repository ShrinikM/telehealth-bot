from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(value: str | None) -> list[str]:
    if not value:
        return ["http://localhost:5173"]
    return [origin.strip() for origin in value.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    model_path: Path
    allowed_origins: list[str]
    ollama_enabled: bool
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    chat_session_ttl_seconds: int = 1800
    chat_max_sessions: int = 200


def load_settings() -> Settings:
    raw_model_path = os.getenv("MODEL_PATH", "models/triage_pipeline.joblib").strip()
    model_path = Path(raw_model_path)
    if not model_path.is_absolute():
        model_path = (BACKEND_DIR / model_path).resolve()

    timeout_raw = os.getenv("OLLAMA_TIMEOUT_SECONDS", "8.0").strip()
    try:
        timeout_seconds = max(1.0, float(timeout_raw))
    except ValueError:
        timeout_seconds = 8.0

    return Settings(
        model_path=model_path,
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS")),
        ollama_enabled=_parse_bool(os.getenv("OLLAMA_ENABLED"), default=True),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        ollama_timeout_seconds=timeout_seconds,
    )


settings = load_settings()
