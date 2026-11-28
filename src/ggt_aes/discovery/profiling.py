# Deterministic dataset intake + profiling (leak/echo/high-cardinality guards)
# (extracted from notebook cell 74; logic unchanged)
import hashlib
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# ============================================================
# DATA LOADING + DETERMINISTIC PROFILING
# ============================================================
def detect_task(y: pd.Series) -> str:
    if (not pd.api.types.is_numeric_dtype(y)) or pd.api.types.is_bool_dtype(y):
        return "classification"
    nunique = int(y.nunique(dropna=True))
    n = max(int(y.notna().sum()), 1)
    threshold = min(20, max(2, int(math.sqrt(n))))
    if nunique <= threshold and (nunique / n) <= 0.05:
        return "classification"
    return "regression"


def load_discovery_data(path: str = "", target_column: str = "", task_type: str = "auto", seed: int = 42, max_rows: int = 5000):
    if path:
        source_path = Path(path)
        if not source_path.exists():
            raise FileNotFoundError(f"Dataset not found: {source_path}")
        if not target_column:
            raise ValueError("Set DISCOVERY_TARGET_COLUMN explicitly when using your CSV; target inference is not silent.")
        frame = pd.read_csv(source_path)
        if target_column not in frame.columns:
            raise KeyError(f"Target column {target_column!r} not found. Columns: {list(frame.columns)[:30]}")
        source = {"kind": "user_csv", "path": str(source_path.resolve()), "demo_only": False}
    else:
        data = load_breast_cancer(as_frame=True)
        frame = data.frame.copy()
        target_column = "target"
        source = {
            "kind": "bundled_sklearn_demo",
            "name": "Breast Cancer Wisconsin (Diagnostic) dataset",
            "demo_only": True,
            "note": "Offline mechanics smoke-test only; not evidence for a broad scientific claim."
        }

    if frame.empty or target_column not in frame.columns:
        raise ValueError("The loaded dataset is empty or lacks the target column.")
    original_shape = [int(frame.shape[0]), int(frame.shape[1])]
    target_missing_rows = int(frame[target_column].isna().sum())
    frame = frame.loc[frame[target_column].notna()].copy()
    if frame.empty:
        raise ValueError("No rows remain after removing missing target values.")
    if target_column not in frame.columns:
        raise ValueError("Target column is missing after data cleaning.")

    y = frame[target_column].copy()
    X = frame.drop(columns=[target_column]).copy()

    # Catch exact target echoes under a second column name (common CSV leakage bug).
    # The removed column names are recorded in the profile; this is never silent.
    target_echo_features = []
    y_reset = pd.Series(y).reset_index(drop=True)
    for col in list(X.columns):
        x_reset = X[col].reset_index(drop=True)
        same_values = False
        try:
            same_values = x_reset.astype(str).equals(y_reset.astype(str))
        except Exception:
            same_values = False
        if not same_values and pd.api.types.is_numeric_dtype(x_reset) and pd.api.types.is_numeric_dtype(y_reset):
            try:
                same_values = bool(np.array_equal(x_reset.to_numpy(dtype=float), y_reset.to_numpy(dtype=float), equal_nan=True))
            except Exception:
                same_values = False
        if same_values:
            target_echo_features.append(str(col))
    if target_echo_features:
        X = X.drop(columns=target_echo_features, errors="ignore")

    all_null_or_target_only = [str(c) for c in X.columns if X[c].isna().all()]
    X = X.drop(columns=all_null_or_target_only, errors="ignore")

    # Prevent accidental one-hot expansion of near-unique free-text columns.
    high_cardinality_text = []
    for col in list(X.select_dtypes(include=["object", "string", "category"]).columns):
        nunique = int(X[col].nunique(dropna=True))
        if nunique > 100 and (nunique / max(len(X), 1)) > 0.50:
            high_cardinality_text.append(str(col))
    if high_cardinality_text:
        X = X.drop(columns=high_cardinality_text, errors="ignore")

    if X.shape[1] == 0:
        raise ValueError("No usable features remain after removing the target and all-null/high-cardinality text columns.")

    resolved_task = detect_task(y) if task_type == "auto" else task_type
    if resolved_task not in {"classification", "regression"}:
        raise ValueError("Task type must be auto, classification, or regression.")
    if resolved_task == "classification" and y.nunique() < 2:
        raise ValueError("Classification target has fewer than two classes.")

    sampled = False
    rows_before_sampling = len(X)
    if len(X) > max_rows:
        try:
            stratify = y if resolved_task == "classification" else None
            X, _, y, _ = train_test_split(
                X, y, train_size=max_rows, random_state=seed, stratify=stratify
            )
            sampled = True
        except Exception as exc:
            warnings.warn(f"Could not stratify down to {max_rows} rows ({exc}); retaining all {len(X)} rows.")

    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    if resolved_task == "classification":
        min_class_count = int(y.value_counts().min())
        if min_class_count < 2:
            raise ValueError("Every classification class needs at least two examples for cross-validation.")

    numeric_feature_columns = list(X.select_dtypes(include=["number"]).columns)
    feature_missing_by_column = {str(col): int(X[col].isna().sum()) for col in X.columns if int(X[col].isna().sum()) > 0}
    numeric_missing_values = int(X[numeric_feature_columns].isna().sum().sum()) if numeric_feature_columns else 0
    profile = {
        "source": source,
        "task_type": resolved_task,
        "target_column": str(target_column),
        "original_shape_rows_columns": original_shape,
        "usable_rows": int(len(X)),
        "usable_features": int(X.shape[1]),
        "numeric_features": int(len(numeric_feature_columns)),
        "categorical_features": int(X.shape[1] - len(numeric_feature_columns)),
        "missing_target_rows_removed": target_missing_rows,
        "feature_missing_values": int(X.isna().sum().sum()),
        "numeric_feature_missing_values": numeric_missing_values,
        "feature_missing_fraction": float(X.isna().sum().sum() / max(X.size, 1)),
        "feature_missing_by_column": feature_missing_by_column,
        "all_null_features_removed": all_null_or_target_only,
        "target_echo_features_removed": target_echo_features,
        "high_cardinality_text_features_excluded": high_cardinality_text,
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "sampled_for_compute_budget": bool(sampled),
        "rows_before_sampling": int(rows_before_sampling),
        "max_rows_cap": int(max_rows),
        "target_missing_values_after_cleaning": int(pd.Series(y).isna().sum()),
    }
    if resolved_task == "classification":
        counts = y.value_counts(dropna=False)
        profile["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        profile["minority_to_majority_ratio"] = float(counts.min() / max(counts.max(), 1))
    else:
        profile["target_mean"] = float(pd.to_numeric(y, errors="coerce").mean())
        profile["target_std"] = float(pd.to_numeric(y, errors="coerce").std(ddof=1) or 0.0)
    digest = hashlib.sha256()
    digest.update("|".join(map(str, X.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    profile["dataset_fingerprint_sha256"] = digest.hexdigest()
    return X, y, profile

