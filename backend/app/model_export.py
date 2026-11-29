"""Helper for exporting the fitted scikit-learn pipeline from Triage_classifier.ipynb.

Run this from the notebook after fitting your full preprocessing + classifier Pipeline
so the backend loads the exact same TF-IDF vectorizer, encoders, feature order, and
classifier without retraining on server startup.
"""

from pathlib import Path
from typing import Any

import joblib

DEFAULT_LABEL_MAPPING: dict[Any, str] = {
    1: "High",
    2: "High",
    3: "Medium",
    4: "Low",
    5: "Low",
    "1": "High",
    "2": "High",
    "3": "Medium",
    "4": "Low",
    "5": "Low",
    "High": "High",
    "Medium": "Medium",
    "Low": "Low",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}


def export_triage_pipeline(
    pipeline: Any,
    output_path: str | Path = "backend/models/triage_pipeline.joblib",
    *,
    feature_columns: list[str] | None = None,
    column_mapping: dict[str, str] | None = None,
    categorical_values: dict[str, list[Any]] | None = None,
    numeric_bounds: dict[str, tuple[float | None, float | None]] | None = None,
    label_mapping: dict[Any, str] | None = None,
    is_calibrated: bool = False,
) -> Path:
    """Save a fitted scikit-learn pipeline and optional schema metadata for inference.

    Args:
        pipeline: Fitted sklearn Pipeline containing all preprocessing (including TF-IDF)
            and the final classifier.
        output_path: Destination .joblib file path.
        feature_columns: Exact column order expected by the pipeline DataFrame input.
            If omitted, uses `list(pipeline.feature_names_in_)` when available.
        column_mapping: Optional mapping from API field names (e.g. "systolic_bp")
            to the notebook DataFrame column names (e.g. "SBP").
        categorical_values: Optional mapping from API field names to exact allowed values
            from the notebook/data dictionary.
        numeric_bounds: Optional mapping from API field names to (min_value, max_value)
            from the notebook/data dictionary.
        label_mapping: Optional mapping from raw model output classes to
            "Low", "Medium", or "High". Defaults to KTAS 1-2=High, 3=Medium, 4-5=Low.
        is_calibrated: Set True only if the exported classifier outputs calibrated
            probabilities (e.g., via CalibratedClassifierCV).
    """
    resolved_columns = feature_columns
    if resolved_columns is None and hasattr(pipeline, "feature_names_in_"):
        resolved_columns = [str(col) for col in pipeline.feature_names_in_]

    bundle = {
        "pipeline": pipeline,
        "feature_columns": resolved_columns,
        "column_mapping": column_mapping or {},
        "categorical_values": categorical_values or {},
        "numeric_bounds": numeric_bounds or {},
        "label_mapping": label_mapping or DEFAULT_LABEL_MAPPING,
        "is_calibrated": bool(is_calibrated),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    return destination
