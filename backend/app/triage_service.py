from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.guidance import UrgencyLevel, get_approved_guidance
from app.model_export import DEFAULT_LABEL_MAPPING
from app.schemas import TriageRequest

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when the exported classifier pipeline is missing or failed to load."""


class TriageValidationError(ValueError):
    """Raised when input values violate the loaded model's expected schema or categories."""


@dataclass(frozen=True)
class PredictionResult:
    urgency: UrgencyLevel
    guidance: str
    confidence: float | None
    confidence_is_calibrated: bool


class TriageService:
    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._pipeline: Any | None = None
        self._feature_columns: list[str] | None = None
        self._column_mapping: dict[str, str] = {}
        self._categorical_values: dict[str, set[Any]] = {}
        self._numeric_bounds: dict[str, tuple[float | None, float | None]] = {}
        self._label_mapping: dict[Any, str] = dict(DEFAULT_LABEL_MAPPING)
        self._is_calibrated: bool = False
        self._load_error: str | None = None

        self.load_model()

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None and self._load_error is None

    @property
    def status_message(self) -> str:
        if self.is_ready:
            return "Classifier pipeline loaded and ready."
        return self._load_error or "Classifier pipeline is not loaded."

    @property
    def allowed_categories(self) -> dict[str, list[Any]]:
        return {k: sorted(v, key=lambda item: str(item)) for k, v in self._categorical_values.items()}

    def load_model(self) -> None:
        self._pipeline = None
        self._load_error = None

        if not self._model_path.exists():
            self._load_error = (
                "Triage model artifact not found. Export the fitted pipeline from "
                "Triage_classifier.ipynb and configure MODEL_PATH."
            )
            logger.warning("Classifier artifact not found at configured MODEL_PATH.")
            return

        try:
            loaded = joblib.load(self._model_path)
        except Exception:
            self._load_error = (
                "Failed to load triage model artifact. Verify the exported file and "
                "scikit-learn version compatibility."
            )
            logger.exception("Failed to deserialize classifier artifact.")
            return

        if isinstance(loaded, dict) and "pipeline" in loaded:
            pipeline = loaded["pipeline"]
            feature_columns = loaded.get("feature_columns")
            column_mapping = loaded.get("column_mapping") or {}
            categorical_values = loaded.get("categorical_values") or {}
            numeric_bounds = loaded.get("numeric_bounds") or {}
            label_mapping = loaded.get("label_mapping") or DEFAULT_LABEL_MAPPING
            is_calibrated = bool(loaded.get("is_calibrated", False))
        else:
            pipeline = loaded
            feature_columns = None
            column_mapping = {}
            categorical_values = {}
            numeric_bounds = {}
            label_mapping = DEFAULT_LABEL_MAPPING
            is_calibrated = False

        if not hasattr(pipeline, "predict"):
            self._load_error = "Loaded artifact does not provide a scikit-learn predict() method."
            logger.error("Loaded artifact missing predict() method.")
            return

        if feature_columns is None and hasattr(pipeline, "feature_names_in_"):
            feature_columns = [str(col) for col in pipeline.feature_names_in_]

        self._pipeline = pipeline
        self._feature_columns = list(feature_columns) if feature_columns else None
        self._column_mapping = dict(column_mapping)
        self._categorical_values = {
            key: set(values) for key, values in categorical_values.items()
        }
        self._numeric_bounds = dict(numeric_bounds)
        self._label_mapping = dict(label_mapping)
        self._is_calibrated = is_calibrated

        self._inspect_pipeline_categories(pipeline)
        logger.info("Classifier pipeline loaded successfully.")

    def _inspect_pipeline_categories(self, pipeline: Any) -> None:
        """Extract fitted categories from OneHotEncoder/OrdinalEncoder steps if present."""
        reverse_mapping = {v: k for k, v in self._column_mapping.items()}

        steps = getattr(pipeline, "steps", None)
        if not steps:
            return

        for _, step in steps:
            transformers = getattr(step, "transformers_", None)
            if not transformers:
                continue
            for _, transformer, columns in transformers:
                encoder = self._find_category_encoder(transformer)
                if encoder is None or not hasattr(encoder, "categories_"):
                    continue
                if isinstance(columns, (str, int)):
                    col_list = [columns]
                else:
                    col_list = list(columns)
                for col_name, cats in zip(col_list, encoder.categories_):
                    api_field = reverse_mapping.get(str(col_name), str(col_name))
                    if api_field not in self._categorical_values:
                        self._categorical_values[api_field] = {
                            item.item() if isinstance(item, np.generic) else item
                            for item in cats
                        }

    @staticmethod
    def _find_category_encoder(transformer: Any) -> Any | None:
        if hasattr(transformer, "categories_"):
            return transformer
        sub_steps = getattr(transformer, "steps", None)
        if sub_steps:
            for _, sub_step in sub_steps:
                if hasattr(sub_step, "categories_"):
                    return sub_step
        return None

    def _validate_against_model_schema(self, payload: dict[str, Any]) -> None:
        for field_name, allowed in self._categorical_values.items():
            if field_name not in payload:
                continue
            value = payload[field_name]
            if value not in allowed:
                allowed_display = ", ".join(str(v) for v in sorted(allowed, key=str))
                raise TriageValidationError(
                    f"Unsupported value for {field_name}. Allowed values: {allowed_display}."
                )

        for field_name, bounds in self._numeric_bounds.items():
            if field_name not in payload:
                continue
            value = float(payload[field_name])
            min_val, max_val = bounds
            if min_val is not None and value < min_val:
                raise TriageValidationError(
                    f"{field_name} must be at least {min_val}."
                )
            if max_val is not None and value > max_val:
                raise TriageValidationError(
                    f"{field_name} must be at most {max_val}."
                )

    def _build_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        mapped_row: dict[str, Any] = {}
        for api_field, value in payload.items():
            col_name = self._column_mapping.get(api_field, api_field)
            mapped_row[col_name] = value

        if self._feature_columns:
            missing = [col for col in self._feature_columns if col not in mapped_row]
            if missing:
                raise TriageValidationError(
                    "Model feature columns do not match API input fields. "
                    f"Missing mapped columns: {', '.join(missing)}. "
                    "Provide column_mapping when exporting the pipeline."
                )
            ordered_row = {col: mapped_row[col] for col in self._feature_columns}
            return pd.DataFrame([ordered_row], columns=self._feature_columns)

        return pd.DataFrame([mapped_row])

    def _map_prediction_label(self, raw_label: Any) -> UrgencyLevel:
        if isinstance(raw_label, np.generic):
            raw_label = raw_label.item()

        mapped = self._label_mapping.get(raw_label)
        if mapped is None and isinstance(raw_label, str):
            mapped = self._label_mapping.get(raw_label.strip())

        if mapped not in {"Low", "Medium", "High"}:
            raise ModelNotReadyError(
                "Classifier returned an unsupported urgency label. "
                "Verify label_mapping in the exported model bundle."
            )
        return mapped  # type: ignore[return-value]

    def predict(self, request: TriageRequest) -> PredictionResult:
        if not self.is_ready or self._pipeline is None:
            raise ModelNotReadyError(self.status_message)

        payload = request.model_dump()
        self._validate_against_model_schema(payload)
        frame = self._build_dataframe(payload)

        try:
            raw_predictions = self._pipeline.predict(frame)
        except Exception as exc:
            logger.exception("Classifier inference failed.")
            raise TriageValidationError(
                "Unable to evaluate the submitted values with the loaded classifier. "
                "Check that input types and categories match the exported notebook pipeline."
            ) from exc

        urgency = self._map_prediction_label(raw_predictions[0])

        confidence: float | None = None
        if self._is_calibrated and hasattr(self._pipeline, "predict_proba"):
            try:
                probs = self._pipeline.predict_proba(frame)[0]
                confidence = round(float(np.max(probs)), 4)
            except Exception:
                confidence = None

        return PredictionResult(
            urgency=urgency,
            guidance=get_approved_guidance(urgency),
            confidence=confidence,
            confidence_is_calibrated=self._is_calibrated and confidence is not None,
        )
