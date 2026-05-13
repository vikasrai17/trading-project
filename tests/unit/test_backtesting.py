import pandas as pd
import pytest

from trading_lstm_attention.backtesting import (
    generate_walk_forward_windows,
    run_backtest,
    run_walk_forward_backtest,
    save_backtest_results,
)


def test_backtest_returns_equity_curve() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5),
            "close": [100, 101, 99, 102, 104],
            "probability_up": [0.6, 0.7, 0.2, 0.8, 0.4],
        }
    )

    result = run_backtest(frame, "probability_up", 0.55, 1000, 1)

    assert len(result.equity_curve) == 5
    assert result.trades >= 1
    assert "benchmark_equity" in result.equity_curve.columns
    assert result.metrics.sharpe_ratio == result.metrics.sharpe_ratio


def test_backtest_applies_one_bar_execution_delay_and_transaction_costs() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4),
            "close": [100, 110, 121, 100],
            "probability_up": [0.9, 0.9, 0.1, 0.1],
        }
    )

    result = run_backtest(frame, "probability_up", 0.55, 1000, 10)
    curve = result.equity_curve

    assert curve["position"].tolist() == [0, 1, 1, 0]
    assert curve["trade_size"].tolist() == [0, 1, 0, 1]
    assert curve["transaction_cost"].tolist() == [0, 0.001, 0, 0.001]
    assert result.metrics.benchmark_total_return == pytest.approx(0)


def test_generate_walk_forward_windows() -> None:
    windows = generate_walk_forward_windows(row_count=20, train_window=10, test_window=5, step_size=5)

    assert len(windows) == 2
    assert windows[0].train_start == 0
    assert windows[0].test_start == 10
    assert windows[1].test_start == 15


def test_walk_forward_backtest_uses_prediction_provider() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20),
            "close": range(100, 120),
        }
    )

    def provider(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> pd.DataFrame:
        assert train_frame["date"].max() < test_frame["date"].min()
        predictions = test_frame.copy()
        predictions["probability_up"] = 0.7
        return predictions

    result = run_walk_forward_backtest(
        frame=frame,
        prediction_provider=provider,
        threshold=0.55,
        initial_cash=1000,
        transaction_cost_bps=1,
        train_window=10,
        test_window=5,
        step_size=5,
    )

    assert len(result.equity_curve) == 10
    assert result.metrics.total_return > 0
    assert "walk_forward_window" in result.equity_curve.columns


def test_save_backtest_results(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5),
            "close": [100, 101, 99, 102, 104],
            "probability_up": [0.6, 0.7, 0.2, 0.8, 0.4],
        }
    )
    result = run_backtest(frame, "probability_up", 0.55, 1000, 1)

    results_path, metrics_path = save_backtest_results(result, tmp_path)

    assert results_path.exists()
    assert metrics_path.exists()
