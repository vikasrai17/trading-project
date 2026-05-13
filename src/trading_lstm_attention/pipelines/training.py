import logging
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from trading_lstm_attention.config import AppConfig
from trading_lstm_attention.data import SequenceDataset, create_sequences, load_ohlcv
from trading_lstm_attention.features import build_features
from trading_lstm_attention.models import build_lstm_attention_model, resolve_torch_device
from trading_lstm_attention.utils.reproducibility import set_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    checkpoint_path: Path
    best_validation_loss: float
    best_epoch: int
    metrics: dict[str, float]


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.wait = 0

    def step(self, validation_loss: float, epoch: int) -> bool:
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.best_epoch = epoch
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience


def _split_by_time(
    frame: pd.DataFrame,
    config: AppConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    date_column = config.data.date_column
    symbol_column = config.data.symbol_column
    sequence_length = config.data.sequence_length
    train_frames: list[pd.DataFrame] = []
    validation_frames: list[pd.DataFrame] = []
    groups = frame.groupby(symbol_column, sort=False) if symbol_column in frame.columns else [(None, frame)]

    for _, group in groups:
        ordered = group.sort_values(date_column).reset_index(drop=True)
        train_end = int(len(ordered) * config.data.train_split)
        validation_end = int(len(ordered) * (config.data.train_split + config.data.validation_split))
        validation_start = max(train_end - sequence_length, 0)

        train_frames.append(ordered.iloc[:train_end].copy())
        validation_frames.append(ordered.iloc[validation_start:validation_end].copy())

    train_frame = pd.concat(train_frames, ignore_index=True)
    validation_frame = pd.concat(validation_frames, ignore_index=True)
    return train_frame, validation_frame


def _create_sequence_arrays(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    sequence_length: int,
    symbol_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    if symbol_column not in frame.columns:
        return create_sequences(frame, feature_columns, target_column, sequence_length)

    sequence_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for _, group in frame.groupby(symbol_column, sort=False):
        sequences, labels = create_sequences(group, feature_columns, target_column, sequence_length)
        if len(sequences):
            sequence_parts.append(sequences)
            label_parts.append(labels)

    if not sequence_parts:
        return (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.concatenate(sequence_parts), np.concatenate(label_parts)


def _make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    config: AppConfig,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        SequenceDataset(features, labels),
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory and device.type == "cuda",
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for batch_features, batch_targets in loader:
        batch_features = batch_features.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            logits, _ = model(batch_features)
            loss = criterion(logits, batch_targets)
            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy().ravel())
        targets.append(batch_targets.detach().cpu().numpy().ravel())

    average_loss = total_loss / max(len(loader), 1)
    return average_loss, np.concatenate(probabilities), np.concatenate(targets)


def _classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    prefix: str,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        f"{prefix}_accuracy": accuracy_score(targets, predictions),
        f"{prefix}_precision": precision_score(targets, predictions, zero_division=0),
        f"{prefix}_recall": recall_score(targets, predictions, zero_division=0),
        f"{prefix}_f1": f1_score(targets, predictions, zero_division=0),
    }
    if len(np.unique(targets)) > 1:
        metrics[f"{prefix}_roc_auc"] = roc_auc_score(targets, probabilities)
        metrics[f"{prefix}_roc_auc_defined"] = 1.0
    else:
        metrics[f"{prefix}_roc_auc"] = 0.5
        metrics[f"{prefix}_roc_auc_defined"] = 0.0
    return {name: float(value) for name, value in metrics.items()}


def _save_confusion_matrix(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> Path:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    matrix_frame = pd.DataFrame(
        matrix,
        index=["actual_down", "actual_up"],
        columns=["predicted_down", "predicted_up"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "confusion_matrix.csv"
    matrix_frame.to_csv(output_path)
    return output_path


def _save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    scaler: StandardScaler,
    feature_columns: list[str],
    config: AppConfig,
    epoch: int,
    validation_loss: float,
    metrics: dict[str, float],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "validation_loss": validation_loss,
            "metrics": metrics,
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "scaler": scaler,
            "model_config": model.mlflow_params(),
            "config": config.model_dump(),
        },
        checkpoint_path,
    )


def _configure_mlflow(config: AppConfig) -> None:
    tracking_uri = config.mlflow.tracking_uri
    if "://" not in tracking_uri:
        Path(tracking_uri).mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)


def _log_run_context(
    config: AppConfig,
    input_path: str | Path,
    feature_columns: list[str],
    model: nn.Module,
    device: torch.device,
    train_sequences: int,
    validation_sequences: int,
) -> None:
    mlflow.set_tags(
        {
            "project": config.project.name,
            "model_type": "lstm_attention",
            "task": "next_day_direction_binary_classification",
            "framework": "pytorch",
        }
    )
    mlflow.log_params(model.mlflow_params())
    mlflow.log_params(
        {
            "batch_size": config.training.batch_size,
            "epochs": config.training.epochs,
            "learning_rate": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "early_stopping_patience": config.training.early_stopping_patience,
            "early_stopping_min_delta": config.training.early_stopping_min_delta,
            "classification_threshold": config.training.classification_threshold,
            "device": str(device),
            "feature_count": len(feature_columns),
            "train_sequences": train_sequences,
            "validation_sequences": validation_sequences,
            "input_path": str(input_path),
        }
    )
    mlflow.log_dict(config.model_dump(mode="json"), "config/config.yaml.json")
    mlflow.log_dict({"feature_columns": feature_columns}, "features/feature_columns.json")


def _log_best_run_outputs(
    model: nn.Module,
    checkpoint_path: Path,
    confusion_matrix_path: Path,
    best_metrics: dict[str, float],
    config: AppConfig,
) -> None:
    mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
    mlflow.log_artifact(str(confusion_matrix_path), artifact_path="reports")
    mlflow.log_metrics({f"best_{name}": value for name, value in best_metrics.items()})

    if config.mlflow.log_pytorch_model:
        input_example = model.input_example().cpu().numpy()
        mlflow.pytorch.log_model(
            pytorch_model=model.cpu(),
            artifact_path="model",
            input_example=input_example,
        )


def run_training(config: AppConfig, input_path: str | Path) -> Path:
    result = run_training_pipeline(config, input_path)
    return result.checkpoint_path


def run_training_pipeline(config: AppConfig, input_path: str | Path) -> TrainingResult:
    set_seed(config.project.seed)
    device = resolve_torch_device(config.training.device)
    LOGGER.info("Training on device: %s", device)

    raw = load_ohlcv(input_path, config.data.required_columns)
    featured, feature_columns = build_features(raw, config.features, config.data)
    train_frame, validation_frame = _split_by_time(featured, config)
    if train_frame.empty or validation_frame.empty:
        raise ValueError("Train/validation split produced an empty dataset.")

    scaler = StandardScaler()
    train_frame.loc[:, feature_columns] = scaler.fit_transform(train_frame[feature_columns])
    validation_frame.loc[:, feature_columns] = scaler.transform(validation_frame[feature_columns])

    train_sequences, train_labels = _create_sequence_arrays(
        train_frame,
        feature_columns,
        "target",
        config.data.sequence_length,
        config.data.symbol_column,
    )
    validation_sequences, validation_labels = _create_sequence_arrays(
        validation_frame,
        feature_columns,
        "target",
        config.data.sequence_length,
        config.data.symbol_column,
    )
    if len(train_sequences) == 0 or len(validation_sequences) == 0:
        raise ValueError("Not enough rows to create train and validation sequences.")

    train_loader = _make_loader(train_sequences, train_labels, config, shuffle=True, device=device)
    validation_loader = _make_loader(
        validation_sequences,
        validation_labels,
        config,
        shuffle=False,
        device=device,
    )

    model = build_lstm_attention_model(config, input_size=len(feature_columns)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    early_stopping = EarlyStopping(
        patience=config.training.early_stopping_patience,
        min_delta=config.training.early_stopping_min_delta,
    )

    _configure_mlflow(config)

    checkpoint_path = Path(config.paths.model_dir) / config.training.checkpoint_filename
    report_dir = Path(config.paths.artifact_dir) / "reports"
    best_metrics: dict[str, float] = {}

    with mlflow.start_run(run_name=config.mlflow.run_name):
        _log_run_context(
            config=config,
            input_path=input_path,
            feature_columns=feature_columns,
            model=model,
            device=device,
            train_sequences=len(train_sequences),
            validation_sequences=len(validation_sequences),
        )

        for epoch in range(config.training.epochs):
            train_loss, train_probabilities, train_targets = _run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
            )
            validation_loss, validation_probabilities, validation_targets = _run_epoch(
                model,
                validation_loader,
                criterion,
                device,
            )

            train_metrics = _classification_metrics(
                train_targets,
                train_probabilities,
                config.training.classification_threshold,
                "train",
            )
            validation_metrics = _classification_metrics(
                validation_targets,
                validation_probabilities,
                config.training.classification_threshold,
                "validation",
            )
            epoch_metrics = {
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                **train_metrics,
                **validation_metrics,
            }
            mlflow.log_metrics(epoch_metrics, step=epoch)
            LOGGER.info(
                "Epoch %s/%s | train_loss=%.5f | validation_loss=%.5f | validation_f1=%.4f",
                epoch + 1,
                config.training.epochs,
                train_loss,
                validation_loss,
                validation_metrics["validation_f1"],
            )

            should_stop = early_stopping.step(validation_loss, epoch)
            if early_stopping.best_epoch == epoch:
                best_metrics = epoch_metrics
                _save_checkpoint(
                    checkpoint_path,
                    model,
                    scaler,
                    feature_columns,
                    config,
                    epoch,
                    validation_loss,
                    best_metrics,
                )
                confusion_matrix_path = _save_confusion_matrix(
                    validation_targets,
                    validation_probabilities,
                    config.training.classification_threshold,
                    report_dir,
                )

            if should_stop:
                LOGGER.info("Early stopping triggered at epoch %s", epoch + 1)
                break

        mlflow.log_metric("best_validation_loss", early_stopping.best_loss)
        mlflow.log_metric("best_epoch", early_stopping.best_epoch)
        _log_best_run_outputs(
            model=model,
            checkpoint_path=checkpoint_path,
            confusion_matrix_path=confusion_matrix_path,
            best_metrics=best_metrics,
            config=config,
        )
        model.to(device)

    return TrainingResult(
        checkpoint_path=checkpoint_path,
        best_validation_loss=early_stopping.best_loss,
        best_epoch=early_stopping.best_epoch,
        metrics=best_metrics,
    )
