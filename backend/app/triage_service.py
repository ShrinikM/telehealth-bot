from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.guidance import UrgencyLevel, get_approved_guidance
from app.model_export import DEFAULT_LABEL_MAPPING
from app.model_schema import (
    DEFAULT_COLUMN_MAPPING,
    FIELDS_BY_NAME,
    MODEL_FIELDS,
    field_label,
    get_verified_choices,
)
from app.schemas import PredictionFactor, PublicChoice, PublicFieldConfig, TriageRequest

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when the exported classifier pipeline is missing or failed to load."""


class TriageValidationError(ValueError):
    """Raised when input values are invalid or missing required values for the model."""


@dataclass(frozen=True)
class PredictionResult:
    urgency: UrgencyLevel
    guidance: str
    confidence: float | None
    confidence_is_calibrated: bool
    factors: list[PredictionFactor] = field(default_factory=list)
    imputed_fields: list[str] = field(default_factory=list)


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
        return {
            k: sorted(v, key=lambda item: str(item))
            for k, v in self._categorical_values.items()
        }

    def get_public_field_configs(self) -> list[PublicFieldConfig]:
        """Return backend-owned public field definitions for the frontend."""
        configs: list[PublicFieldConfig] = []
        allowed_map = self.allowed_categories
        for spec in MODEL_FIELDS:
            allowed_raw = allowed_map.get(spec.api_name)
            verified_pairs = (
                get_verified_choices(spec.api_name, allowed_raw)
                if spec.value_type == "category"
                else []
            )
            choices = [PublicChoice(value=code, label=lbl) for code, lbl in verified_pairs]
            choices_available = True if spec.value_type != "category" else bool(choices)
            configs.append(
                PublicFieldConfig(
                    name=spec.api_name,
                    section=spec.section,
                    label=spec.label,
                    description=spec.description,
                    question=spec.question,
                    unit=spec.unit,
                    helper_text=spec.helper_text,
                    allow_unknown=spec.allow_unknown,
                    value_type=spec.value_type,
                    required=spec.required,
                    ask_in_chat=spec.ask_in_chat,
                    choices=choices,
                    choices_available=choices_available,
                )
            )
        return configs

    def load_model(self) -> None:
        self._pipeline = None
        self._load_error = None

        if not self._model_path.exists():
            self._load_error = "Triage model is not available right now."
            logger.warning("Classifier artifact not found at configured MODEL_PATH.")
            return

        try:
            loaded = joblib.load(self._model_path)
        except Exception:
            self._load_error = "Triage model could not be loaded."
            logger.exception("Failed to deserialize classifier artifact.")
            return

        if isinstance(loaded, dict) and "pipeline" in loaded:
            pipeline = loaded["pipeline"]
            feature_columns = loaded.get("feature_columns")
            column_mapping = {**DEFAULT_COLUMN_MAPPING, **(loaded.get("column_mapping") or {})}
            categorical_values = loaded.get("categorical_values") or {}
            numeric_bounds = loaded.get("numeric_bounds") or {}
            label_mapping = loaded.get("label_mapping") or DEFAULT_LABEL_MAPPING
            is_calibrated = bool(loaded.get("is_calibrated", False))
        else:
            pipeline = loaded
            feature_columns = None
            column_mapping = dict(DEFAULT_COLUMN_MAPPING)
            categorical_values = {}
            numeric_bounds = {}
            label_mapping = DEFAULT_LABEL_MAPPING
            is_calibrated = False

        if not hasattr(pipeline, "predict"):
            self._load_error = "Triage model could not be loaded."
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
                col_list = [columns] if isinstance(columns, (str, int)) else list(columns)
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
            value = payload.get(field_name)
            if value is None:
                # The pipeline's encoders cannot accept missing categories, so ask for it.
                raise TriageValidationError(
                    f"Please enter your {field_label(field_name)}."
                )
            if value not in allowed and str(value) in allowed:
                # Model categories are stored as strings (e.g. "1"); accept int codes too.
                payload[field_name] = str(value)
                value = str(value)
            if value not in allowed:
                verified_pairs = get_verified_choices(field_name, sorted(allowed, key=str))
                if verified_pairs:
                    options = ", ".join(lbl for _, lbl in verified_pairs)
                    raise TriageValidationError(
                        f"Please choose one of the listed options for {field_label(field_name)}: {options}."
                    )
                raise TriageValidationError(
                    f"Please choose one of the listed options for {field_label(field_name)}."
                )

        for field_name, bounds in self._numeric_bounds.items():
            value = payload.get(field_name)
            if value is None:
                continue
            num = float(value)
            min_val, max_val = bounds
            label = field_label(field_name).capitalize()
            if min_val is not None and max_val is not None:
                if num < min_val or num > max_val:
                    raise TriageValidationError(
                        f"{label} must be between {min_val} and {max_val}."
                    )
            elif min_val is not None and num < min_val:
                raise TriageValidationError(f"{label} must be at least {min_val}.")
            elif max_val is not None and num > max_val:
                raise TriageValidationError(f"{label} must be at most {max_val}.")

    def _build_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        mapped_row: dict[str, Any] = {}
        for api_field, value in payload.items():
            col_name = self._column_mapping.get(api_field, api_field)
            # Pass missing values as np.nan so a fitted pipeline imputer handles them.
            mapped_row[col_name] = np.nan if value is None else value

        if self._feature_columns:
            missing = [col for col in self._feature_columns if col not in mapped_row]
            if missing:
                logger.error("Model feature columns do not match API fields: %s", missing)
                raise ModelNotReadyError("Triage model is not configured correctly.")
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
            logger.error("Classifier returned an unsupported urgency label.")
            raise ModelNotReadyError("Triage model is not configured correctly.")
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
                "I couldn't read those values. Please try again."
            ) from exc

        urgency = self._map_prediction_label(raw_predictions[0])

        confidence: float | None = None
        if self._is_calibrated and hasattr(self._pipeline, "predict_proba"):
            try:
                probs = self._pipeline.predict_proba(frame)[0]
                confidence = round(float(np.max(probs)), 4)
            except Exception:
                confidence = None

        factors = self._explain_prediction(frame, payload, raw_predictions[0])
        imputed_fields = self._collect_imputed_fields(payload)

        return PredictionResult(
            urgency=urgency,
            guidance=get_approved_guidance(urgency),
            confidence=confidence,
            confidence_is_calibrated=self._is_calibrated and confidence is not None,
            factors=factors,
            imputed_fields=imputed_fields,
        )

    @staticmethod
    def _collect_imputed_fields(payload: dict[str, Any]) -> list[str]:
        """Return display labels for optional clinical fields left blank and imputed."""
        imputed: list[str] = []
        for spec in MODEL_FIELDS:
            if spec.section == "hospital":
                continue
            if payload.get(spec.api_name) is None:
                imputed.append(spec.label)
        return imputed

    def _explain_prediction(
        self, frame: pd.DataFrame, payload: dict[str, Any], raw_prediction: Any
    ) -> list[PredictionFactor]:
        """Compute exact per-input linear contributions for the predicted class."""
        if self._pipeline is None or not hasattr(self._pipeline, "steps"):
            return []

        steps = self._pipeline.steps
        if len(steps) < 2:
            return []

        prep = steps[0][1]
        clf = steps[-1][1]
        if not hasattr(clf, "coef_") or not hasattr(clf, "classes_") or not hasattr(prep, "get_feature_names_out"):
            return []

        try:
            transformed = prep.transform(frame)
            if hasattr(transformed, "toarray"):
                row_vec = np.asarray(transformed.toarray(), dtype=float).ravel()
            else:
                row_vec = np.asarray(transformed, dtype=float).ravel()

            classes = list(clf.classes_)
            target = raw_prediction.item() if isinstance(raw_prediction, np.generic) else raw_prediction
            class_idx = next(
                (i for i, c in enumerate(classes) if (c.item() if isinstance(c, np.generic) else c) == target),
                None,
            )
            if class_idx is None:
                return []

            coef_vec = np.asarray(clf.coef_[class_idx], dtype=float).ravel()
            if row_vec.shape != coef_vec.shape:
                return []

            contribs = row_vec * coef_vec
            feature_names = prep.get_feature_names_out()
        except Exception:
            logger.exception("Failed to compute linear feature attributions.")
            return []

        reverse_mapping = {v: k for k, v in self._column_mapping.items()}
        model_columns = sorted(reverse_mapping.keys(), key=len, reverse=True)

        grouped: dict[str, float] = {}
        for feat_name, contrib in zip(feature_names, contribs):
            col = self._map_transformed_feature_to_column(str(feat_name), model_columns)
            if col is None:
                continue
            api_field = reverse_mapping.get(col)
            if api_field is None:
                continue
            grouped[api_field] = grouped.get(api_field, 0.0) + float(contrib)

        # Only include patient/clinical inputs the user actually provided.
        # Never describe hospital operational settings (group, patients_per_hour)
        # as reasons for an individual patient's clinical urgency.
        excluded_fields = {"group", "patients_per_hour"}
        provided_contribs = [
            (api_field, score)
            for api_field, score in grouped.items()
            if api_field not in excluded_fields
            and payload.get(api_field) is not None
            and abs(score) > 1e-6
        ]
        if not provided_contribs:
            return []

        positive = [(f, s) for f, s in provided_contribs if s > 0.05]
        if positive:
            positive.sort(key=lambda item: item[1], reverse=True)
            selected = positive[:4]
        else:
            provided_contribs.sort(key=lambda item: abs(item[1]), reverse=True)
            selected = provided_contribs[:3]

        return [
            PredictionFactor(
                field=api_field,
                label=FIELDS_BY_NAME[api_field].label if api_field in FIELDS_BY_NAME else api_field,
                value=self._format_factor_value(api_field, payload[api_field]),
                direction="toward" if score >= 0 else "away",
            )
            for api_field, score in selected
        ]

    @staticmethod
    def _map_transformed_feature_to_column(
        feat_name: str, model_columns_longest_first: list[str]
    ) -> str | None:
        if "__" not in feat_name:
            return None
        prefix, rest = feat_name.split("__", 1)
        if prefix == "txt":
            return "Chief_complain"
        if prefix == "plain_num":
            return rest if rest in model_columns_longest_first else None
        if prefix == "spline_num":
            # Format: <col>_sp_<k>
            if "_sp_" in rest:
                base = rest.rsplit("_sp_", 1)[0]
                if base in model_columns_longest_first:
                    return base
            return None
        if prefix == "cat":
            # Format: <col>_<category_value>
            for col in model_columns_longest_first:
                if rest.startswith(f"{col}_"):
                    return col
            return None
        return None

    def _format_factor_value(self, api_field: str, raw_value: Any) -> str:
        spec = FIELDS_BY_NAME.get(api_field)
        if spec is None:
            return str(raw_value)
        if spec.value_type == "category":
            allowed = self._categorical_values.get(api_field)
            choices = get_verified_choices(
                api_field, sorted(allowed, key=str) if allowed else None
            )
            str_val = str(raw_value)
            for code, label in choices:
                if code == str_val:
                    return label
            return str_val
        if spec.value_type == "number":
            num = float(raw_value)
            formatted = str(int(num)) if num.is_integer() else f"{num:g}"
            return f"{formatted} {spec.unit}" if spec.unit else formatted
        return str(raw_value).strip()
