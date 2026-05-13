import pandas as pd

from trading_lstm_attention.config import load_config
from trading_lstm_attention.features import build_features, run_feature_engineering


def test_build_features_creates_target_and_feature_columns() -> None:
    config = load_config("configs/config.yaml")
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=60),
            "open": range(100, 160),
            "high": range(101, 161),
            "low": range(99, 159),
            "close": range(100, 160),
            "volume": range(1_000_000, 1_000_060),
        }
    )

    featured, columns = build_features(frame, config.features, config.data)

    assert "target" in featured.columns
    assert "rsi_14" in columns
    assert "macd" in columns
    assert "return_20d" in columns
    assert "close_return_lag_5" in columns
    assert "downside_volatility_20" in columns
    assert featured[columns].isna().sum().sum() == 0


def test_build_features_keeps_symbols_separate() -> None:
    config = load_config("configs/config.yaml")
    dates = pd.date_range("2024-01-01", periods=70)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": "AAPL",
                    "open": range(100, 170),
                    "high": range(101, 171),
                    "low": range(99, 169),
                    "close": range(100, 170),
                    "volume": range(1_000_000, 1_000_070),
                }
            ),
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": "MSFT",
                    "open": range(200, 270),
                    "high": range(201, 271),
                    "low": range(199, 269),
                    "close": range(200, 270),
                    "volume": range(2_000_000, 2_000_070),
                }
            ),
        ],
        ignore_index=True,
    )

    featured, columns = build_features(frame, config.features, config.data)

    assert set(featured["symbol"]) == {"AAPL", "MSFT"}
    assert len(columns) == config.model.input_size
    assert featured.groupby("symbol").size().min() > 0


def test_run_feature_engineering_saves_dataset_and_manifest(tmp_path) -> None:
    config = load_config("configs/config.yaml")
    input_path = tmp_path / "ohlcv.csv"
    output_path = tmp_path / "features.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=70),
            "open": range(100, 170),
            "high": range(101, 171),
            "low": range(99, 169),
            "close": range(100, 170),
            "volume": range(1_000_000, 1_000_070),
        }
    ).to_csv(input_path, index=False)

    saved_path, columns, rows = run_feature_engineering(config, input_path, output_path)

    assert saved_path == output_path
    assert output_path.exists()
    assert output_path.with_suffix(".features.txt").exists()
    assert rows > 0
    assert len(columns) == config.model.input_size
