import pandas as pd

from trading_lstm_attention.data.ingestion import _build_processed_dataset, _normalize_ohlcv


def test_normalize_ohlcv_adds_symbol_and_expected_columns() -> None:
    frame = pd.DataFrame(
        {
            "Open": [100, 101],
            "High": [102, 103],
            "Low": [99, 100],
            "Close": [101, 102],
            "Volume": [1_000_000, 1_100_000],
        },
        index=pd.date_range("2024-01-01", periods=2, name="Date"),
    )

    normalized = _normalize_ohlcv(frame, "AAPL")

    assert list(normalized.columns) == ["date", "open", "high", "low", "close", "volume", "symbol"]
    assert normalized["symbol"].unique().tolist() == ["AAPL"]


def test_build_processed_dataset_removes_duplicates_and_orders_rows() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
            "symbol": ["MSFT", "MSFT", "MSFT"],
            "open": [101, 100, 100],
            "high": [103, 102, 102],
            "low": [100, 99, 99],
            "close": [102, 101, 101],
            "volume": [1_100_000, 1_000_000, 1_000_000],
        }
    )

    processed = _build_processed_dataset(frame)

    assert len(processed) == 2
    assert processed["date"].tolist() == sorted(processed["date"].tolist())
