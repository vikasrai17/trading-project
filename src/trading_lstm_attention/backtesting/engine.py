import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

PredictionProvider = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True)
class BacktestMetrics:
    total_return: float
    benchmark_total_return: float
    excess_return: float
    annualized_return: float
    benchmark_annualized_return: float
    sharpe_ratio: float
    benchmark_sharpe_ratio: float
    max_drawdown: float
    benchmark_max_drawdown: float
    trades: int
    win_rate: float


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    metrics: BacktestMetrics
    trades: int
    total_return: float
    max_drawdown: float


def generate_walk_forward_windows(
    row_count: int,
    train_window: int,
    test_window: int,
    step_size: int,
) -> list[WalkForwardWindow]:
    windows: list[WalkForwardWindow] = []
    train_start = 0
    while True:
        train_end = train_start + train_window
        test_start = train_end
        test_end = min(test_start + test_window, row_count)
        if test_start >= row_count or test_end <= test_start:
            break
        windows.append(
            WalkForwardWindow(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        if test_end == row_count:
            break
        train_start += step_size
    return windows


def run_walk_forward_predictions(
    frame: pd.DataFrame,
    prediction_provider: PredictionProvider,
    train_window: int,
    test_window: int,
    step_size: int,
    date_column: str = "date",
) -> pd.DataFrame:
    ordered = frame.sort_values(date_column).reset_index(drop=True)
    windows = generate_walk_forward_windows(len(ordered), train_window, test_window, step_size)
    if not windows:
        raise ValueError("No walk-forward windows could be created from the supplied data.")

    predictions: list[pd.DataFrame] = []
    for index, window in enumerate(windows):
        train_frame = ordered.iloc[window.train_start : window.train_end].copy()
        test_frame = ordered.iloc[window.test_start : window.test_end].copy()
        LOGGER.info(
            "Walk-forward window %s | train=%s:%s | test=%s:%s",
            index,
            window.train_start,
            window.train_end,
            window.test_start,
            window.test_end,
        )
        window_predictions = prediction_provider(train_frame, test_frame).copy()
        window_predictions["walk_forward_window"] = index
        predictions.append(window_predictions)

    return pd.concat(predictions, ignore_index=True)


def _prepare_backtest_frame(
    frame: pd.DataFrame,
    probability_column: str,
    threshold: float,
    allow_short: bool,
) -> pd.DataFrame:
    data = frame.sort_values("date").copy().reset_index(drop=True)
    if probability_column not in data.columns:
        raise ValueError(f"Missing probability column: {probability_column}")
    if "close" not in data.columns:
        raise ValueError("Backtest input must include a close column.")

    data["signal"] = np.where(data[probability_column] >= threshold, 1, -1 if allow_short else 0)
    data["position"] = data["signal"].shift(1).fillna(0)
    data["market_return"] = data["close"].pct_change().fillna(0)
    data["benchmark_return"] = data["market_return"]
    return data


def _apply_position_management(
    frame: pd.DataFrame,
    transaction_cost_bps: float,
) -> pd.DataFrame:
    data = frame.copy()
    data["trade_size"] = data["position"].diff().abs().fillna(data["position"].abs())
    data["transaction_cost"] = data["trade_size"] * (transaction_cost_bps / 10_000)
    data["strategy_return"] = data["position"] * data["market_return"] - data["transaction_cost"]
    return data


def _add_equity_and_drawdown(frame: pd.DataFrame, initial_cash: float) -> pd.DataFrame:
    data = frame.copy()
    data["equity"] = initial_cash * (1 + data["strategy_return"]).cumprod()
    data["benchmark_equity"] = initial_cash * (1 + data["benchmark_return"]).cumprod()
    data["cumulative_return"] = data["equity"] / initial_cash - 1
    data["benchmark_cumulative_return"] = data["benchmark_equity"] / initial_cash - 1
    data["drawdown"] = data["equity"] / data["equity"].cummax() - 1
    data["benchmark_drawdown"] = data["benchmark_equity"] / data["benchmark_equity"].cummax() - 1
    return data


def _annualized_return(total_return: float, periods: int, annualization_factor: int) -> float:
    if periods <= 0:
        return 0.0
    return float((1 + total_return) ** (annualization_factor / periods) - 1)


def _sharpe_ratio(returns: pd.Series, annualization_factor: int) -> float:
    volatility = returns.std(ddof=0)
    if volatility == 0 or np.isnan(volatility):
        return 0.0
    return float((returns.mean() / volatility) * np.sqrt(annualization_factor))


def calculate_backtest_metrics(
    equity_curve: pd.DataFrame,
    annualization_factor: int,
) -> BacktestMetrics:
    total_return = float(equity_curve["cumulative_return"].iloc[-1])
    benchmark_total_return = float(equity_curve["benchmark_cumulative_return"].iloc[-1])
    trades = int((equity_curve["trade_size"] > 0).sum())
    invested_returns = equity_curve.loc[equity_curve["position"] != 0, "strategy_return"]
    win_rate = float((invested_returns > 0).mean()) if len(invested_returns) else 0.0

    return BacktestMetrics(
        total_return=total_return,
        benchmark_total_return=benchmark_total_return,
        excess_return=total_return - benchmark_total_return,
        annualized_return=_annualized_return(
            total_return,
            len(equity_curve),
            annualization_factor,
        ),
        benchmark_annualized_return=_annualized_return(
            benchmark_total_return,
            len(equity_curve),
            annualization_factor,
        ),
        sharpe_ratio=_sharpe_ratio(equity_curve["strategy_return"], annualization_factor),
        benchmark_sharpe_ratio=_sharpe_ratio(equity_curve["benchmark_return"], annualization_factor),
        max_drawdown=float(equity_curve["drawdown"].min()),
        benchmark_max_drawdown=float(equity_curve["benchmark_drawdown"].min()),
        trades=trades,
        win_rate=win_rate,
    )


def run_backtest(
    frame: pd.DataFrame,
    probability_column: str,
    threshold: float,
    initial_cash: float,
    transaction_cost_bps: float,
    annualization_factor: int = 252,
    allow_short: bool = False,
) -> BacktestResult:
    data = _prepare_backtest_frame(frame, probability_column, threshold, allow_short)
    data = _apply_position_management(data, transaction_cost_bps)
    data = _add_equity_and_drawdown(data, initial_cash)
    metrics = calculate_backtest_metrics(data, annualization_factor)
    columns = [
        "date",
        "close",
        probability_column,
        "signal",
        "position",
        "trade_size",
        "transaction_cost",
        "market_return",
        "strategy_return",
        "benchmark_return",
        "equity",
        "benchmark_equity",
        "cumulative_return",
        "benchmark_cumulative_return",
        "drawdown",
        "benchmark_drawdown",
    ]
    if "walk_forward_window" in data.columns:
        columns.insert(1, "walk_forward_window")

    return BacktestResult(
        equity_curve=data[columns],
        metrics=metrics,
        trades=metrics.trades,
        total_return=metrics.total_return,
        max_drawdown=metrics.max_drawdown,
    )


def run_walk_forward_backtest(
    frame: pd.DataFrame,
    prediction_provider: PredictionProvider,
    threshold: float,
    initial_cash: float,
    transaction_cost_bps: float,
    train_window: int,
    test_window: int,
    step_size: int,
    annualization_factor: int = 252,
    allow_short: bool = False,
    probability_column: str = "probability_up",
) -> BacktestResult:
    predictions = run_walk_forward_predictions(
        frame=frame,
        prediction_provider=prediction_provider,
        train_window=train_window,
        test_window=test_window,
        step_size=step_size,
    )
    return run_backtest(
        frame=predictions,
        probability_column=probability_column,
        threshold=threshold,
        initial_cash=initial_cash,
        transaction_cost_bps=transaction_cost_bps,
        annualization_factor=annualization_factor,
        allow_short=allow_short,
    )


def save_backtest_results(
    result: BacktestResult,
    output_dir: str | Path,
    results_filename: str = "backtest_results.csv",
    metrics_filename: str = "backtest_metrics.json",
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    results_path = directory / results_filename
    metrics_path = directory / metrics_filename
    result.equity_curve.to_csv(results_path, index=False)
    metrics_path.write_text(json.dumps(asdict(result.metrics), indent=2), encoding="utf-8")
    LOGGER.info("Saved backtest equity curve to %s", results_path)
    LOGGER.info("Saved backtest metrics to %s", metrics_path)
    return results_path, metrics_path


def save_backtest_plot(
    result: BacktestResult,
    output_path: str | Path,
) -> Path:
    import plotly.graph_objects as go

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=result.equity_curve["date"],
            y=result.equity_curve["equity"],
            name="Strategy",
            mode="lines",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=result.equity_curve["date"],
            y=result.equity_curve["benchmark_equity"],
            name="Buy and hold",
            mode="lines",
        )
    )
    figure.update_layout(
        title="Walk-Forward Backtest Equity",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        template="plotly_white",
    )
    figure.write_html(path)
    LOGGER.info("Saved backtest plot to %s", path)
    return path
