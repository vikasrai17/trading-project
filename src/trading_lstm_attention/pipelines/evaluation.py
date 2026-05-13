import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    confusion_matrix: pd.DataFrame


def _derive_target_from_close(frame: pd.DataFrame) -> pd.Series:
    return (frame["close"].shift(-1) > frame["close"]).astype(int)


def evaluate_predictions(
    frame: pd.DataFrame,
    probability_column: str = "probability_up",
    target_column: str = "target",
    threshold: float = 0.5,
) -> EvaluationResult:
    if probability_column not in frame.columns:
        raise ValueError(f"Missing probability column: {probability_column}")

    evaluation_frame = frame.copy()
    if target_column not in evaluation_frame.columns:
        if "close" not in evaluation_frame.columns:
            raise ValueError(
                f"Missing target column '{target_column}'. Provide it or include close prices."
            )
        evaluation_frame[target_column] = _derive_target_from_close(evaluation_frame)
        evaluation_frame = evaluation_frame.iloc[:-1].copy()

    evaluation_frame = evaluation_frame.dropna(subset=[probability_column, target_column])
    if evaluation_frame.empty:
        raise ValueError("No rows available for evaluation after dropping missing values.")

    probabilities = evaluation_frame[probability_column].to_numpy(dtype=float)
    targets = evaluation_frame[target_column].to_numpy(dtype=int)
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, probabilities))
        if len(np.unique(targets)) > 1
        else 0.5,
        "roc_auc_defined": float(len(np.unique(targets)) > 1),
        "threshold": float(threshold),
        "rows": float(len(evaluation_frame)),
    }

    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    matrix_frame = pd.DataFrame(
        matrix,
        index=["actual_down", "actual_up"],
        columns=["predicted_down", "predicted_up"],
    )
    return EvaluationResult(metrics=metrics, confusion_matrix=matrix_frame)


def save_evaluation_result(
    result: EvaluationResult,
    output_dir: str | Path,
    metrics_filename: str = "evaluation_metrics.json",
    confusion_matrix_filename: str = "evaluation_confusion_matrix.csv",
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / metrics_filename
    confusion_matrix_path = directory / confusion_matrix_filename
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    result.confusion_matrix.to_csv(confusion_matrix_path)
    return metrics_path, confusion_matrix_path
