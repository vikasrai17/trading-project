from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str
    seed: int = 42


class PathsConfig(BaseModel):
    raw_data: Path
    processed_data: Path
    model_dir: Path
    artifact_dir: Path


class DataConfig(BaseModel):
    date_column: str = "date"
    symbol_column: str = "symbol"
    required_columns: list[str]
    sequence_length: int = Field(gt=1)
    train_split: float = Field(gt=0, lt=1)
    validation_split: float = Field(gt=0, lt=1)
    target_horizon: int = Field(default=1, ge=1)


class IngestionConfig(BaseModel):
    tickers: list[str] = Field(min_length=1)
    start_date: str
    end_date: str | None = None
    interval: str = "1d"
    auto_adjust: bool = False
    raw_filename_template: str = "{ticker}_ohlcv_raw.csv"
    processed_filename: str = "ohlcv_processed.csv"


class FeatureConfig(BaseModel):
    rolling_return_windows: list[int] = [1, 5, 10, 20]
    moving_average_windows: list[int]
    volatility_windows: list[int]
    lag_periods: list[int] = [1, 2, 3, 5]
    rsi_window: int
    macd_fast_span: int = 12
    macd_slow_span: int = 26
    macd_signal_span: int = 9


class ModelConfig(BaseModel):
    input_size: int
    hidden_size: int
    num_layers: int
    dropout: float
    bidirectional: bool = False


class TrainingConfig(BaseModel):
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float
    weight_decay: float
    device: str = "auto"
    early_stopping_patience: int = Field(default=5, ge=1)
    early_stopping_min_delta: float = Field(default=0.0, ge=0)
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = True
    classification_threshold: float = Field(default=0.5, gt=0, lt=1)
    checkpoint_filename: str = "lstm_attention_best.pt"


class BacktestConfig(BaseModel):
    initial_cash: float = Field(gt=0)
    transaction_cost_bps: float = Field(ge=0)
    probability_threshold: float = Field(gt=0, lt=1)
    train_window: int = Field(default=504, gt=0)
    test_window: int = Field(default=63, gt=0)
    step_size: int = Field(default=63, gt=0)
    annualization_factor: int = Field(default=252, gt=0)
    allow_short: bool = False
    results_filename: str = "backtest_results.csv"
    metrics_filename: str = "backtest_metrics.json"
    plot_filename: str = "backtest_equity.html"


class MLflowConfig(BaseModel):
    tracking_uri: str
    experiment_name: str
    run_name: str = "lstm_attention_train"
    log_pytorch_model: bool = True


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: Path | None = None


class AppConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    ingestion: IngestionConfig
    features: FeatureConfig
    model: ModelConfig
    training: TrainingConfig
    backtest: BacktestConfig
    mlflow: MLflowConfig
    logging: LoggingConfig


def load_config(path: str | Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = yaml.safe_load(handle)
    return AppConfig.model_validate(payload)
