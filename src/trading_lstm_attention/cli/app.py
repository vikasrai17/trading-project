from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

from trading_lstm_attention.backtesting import run_backtest, save_backtest_plot, save_backtest_results
from trading_lstm_attention.config import load_config
from trading_lstm_attention.data import run_ingestion
from trading_lstm_attention.features import run_feature_engineering
from trading_lstm_attention.inference import DirectionPredictor
from trading_lstm_attention.pipelines import evaluate_predictions, save_evaluation_result
from trading_lstm_attention.pipelines.training import run_training
from trading_lstm_attention.utils.logging import configure_logging

app = typer.Typer(help="LSTM + Attention trading system CLI.")
console = Console()


@app.command()
def ingest(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    tickers: list[str] | None = typer.Option(
        None,
        "--ticker",
        "-t",
        help="Ticker symbol override. Can be provided multiple times.",
    ),
) -> None:
    cfg = load_config(config)
    if tickers:
        cfg = cfg.model_copy(
            update={"ingestion": cfg.ingestion.model_copy(update={"tickers": tickers})}
        )
    configure_logging(cfg.logging.level, cfg.logging.file)
    result = run_ingestion(cfg)
    console.print(f"Downloaded tickers: {', '.join(result.tickers)}")
    console.print(f"Raw files: {len(result.raw_files)}")
    console.print(f"Processed rows: {result.rows}")
    console.print(f"Processed dataset: {result.processed_file}")


@app.command()
def features(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    input_path: Path = typer.Option(
        Path("data/processed/ohlcv_processed.csv"),
        "--input",
        help="CSV file containing normalized OHLCV data.",
    ),
    output: Path = typer.Option(
        Path("data/processed/features.csv"),
        "--output",
        help="Destination for engineered feature dataset.",
    ),
) -> None:
    cfg = load_config(config)
    configure_logging(cfg.logging.level, cfg.logging.file)
    saved_path, feature_columns, row_count = run_feature_engineering(cfg, input_path, output)
    console.print(f"Saved features: {saved_path}")
    console.print(f"Rows: {row_count}")
    console.print(f"Feature columns: {len(feature_columns)}")


@app.command()
def train(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    input_path: Path = typer.Option(..., "--input", help="CSV file containing OHLCV data."),
) -> None:
    cfg = load_config(config)
    configure_logging(cfg.logging.level, cfg.logging.file)
    checkpoint = run_training(cfg, input_path)
    console.print(f"Saved checkpoint: {checkpoint}")


@app.command()
def predict(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    input_path: Path = typer.Option(..., "--input", help="CSV file containing OHLCV data."),
    checkpoint: Path = typer.Option(Path("models/checkpoints/lstm_attention_best.pt")),
    output: Path = typer.Option(Path("artifacts/reports/predictions.csv")),
) -> None:
    cfg = load_config(config)
    configure_logging(cfg.logging.level, cfg.logging.file)
    prediction = DirectionPredictor(cfg, checkpoint).predict_file(input_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(output, index=False)
    console.print(prediction.to_string(index=False))


@app.command()
def infer(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    input_path: Path = typer.Option(..., "--input", help="CSV file containing OHLCV data."),
    checkpoint: Path = typer.Option(Path("models/checkpoints/lstm_attention_best.pt")),
    output: Path = typer.Option(Path("artifacts/reports/predictions.csv")),
) -> None:
    predict(config=config, input_path=input_path, checkpoint=checkpoint, output=output)


@app.command()
def backtest(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    predictions: Path = typer.Option(..., help="CSV with date, close, and probability_up columns."),
    output_dir: Path = typer.Option(Path("artifacts/reports"), help="Directory for backtest outputs."),
) -> None:
    cfg = load_config(config)
    configure_logging(cfg.logging.level, cfg.logging.file)
    frame = pd.read_csv(predictions, parse_dates=["date"])
    result = run_backtest(
        frame=frame,
        probability_column="probability_up",
        threshold=cfg.backtest.probability_threshold,
        initial_cash=cfg.backtest.initial_cash,
        transaction_cost_bps=cfg.backtest.transaction_cost_bps,
        annualization_factor=cfg.backtest.annualization_factor,
        allow_short=cfg.backtest.allow_short,
    )
    results_path, metrics_path = save_backtest_results(
        result,
        output_dir,
        results_filename=cfg.backtest.results_filename,
        metrics_filename=cfg.backtest.metrics_filename,
    )
    plot_path = save_backtest_plot(result, output_dir / cfg.backtest.plot_filename)
    console.print(f"Results: {results_path}")
    console.print(f"Metrics: {metrics_path}")
    console.print(f"Plot: {plot_path}")
    console.print(f"Total return: {result.metrics.total_return:.2%}")
    console.print(f"Benchmark return: {result.metrics.benchmark_total_return:.2%}")
    console.print(f"Sharpe ratio: {result.metrics.sharpe_ratio:.2f}")
    console.print(f"Max drawdown: {result.metrics.max_drawdown:.2%}")
    console.print(f"Trades: {result.metrics.trades}")


@app.command()
def evaluate(
    config: Path = typer.Option(Path("configs/config.yaml"), help="Path to YAML config."),
    predictions: Path = typer.Option(
        ...,
        "--predictions",
        help="CSV with probability and target columns.",
    ),
    probability_column: str = typer.Option("probability_up", help="Prediction probability column."),
    target_column: str = typer.Option("target", help="Binary target column."),
    output_dir: Path = typer.Option(Path("artifacts/reports"), help="Directory for evaluation outputs."),
) -> None:
    cfg = load_config(config)
    configure_logging(cfg.logging.level, cfg.logging.file)
    frame = pd.read_csv(predictions)
    result = evaluate_predictions(
        frame=frame,
        probability_column=probability_column,
        target_column=target_column,
        threshold=cfg.training.classification_threshold,
    )
    metrics_path, confusion_matrix_path = save_evaluation_result(result, output_dir)
    console.print(f"Metrics: {metrics_path}")
    console.print(f"Confusion matrix: {confusion_matrix_path}")
    console.print(f"Accuracy: {result.metrics['accuracy']:.4f}")
    console.print(f"Precision: {result.metrics['precision']:.4f}")
    console.print(f"Recall: {result.metrics['recall']:.4f}")
    console.print(f"F1: {result.metrics['f1']:.4f}")
    console.print(f"ROC-AUC: {result.metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    app()
