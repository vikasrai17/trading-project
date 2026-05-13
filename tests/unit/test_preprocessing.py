import pandas as pd
import pytest

from trading_lstm_attention.data import create_sequences, load_ohlcv


def test_load_ohlcv_normalizes_columns_sorts_dates_and_drops_bad_numeric_rows(tmp_path) -> None:
    input_path = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-03", "2024-01-01", "2024-01-02"],
            " Open ": [102, 100, "bad"],
            "High": [103, 101, 102],
            "Low": [101, 99, 100],
            "Close": [102, 100, 101],
            "Volume": [1_200_000, 1_000_000, 1_100_000],
        }
    ).to_csv(input_path, index=False)

    frame = load_ohlcv(input_path, ["date", "open", "high", "low", "close", "volume"])

    assert list(frame.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert frame["date"].tolist() == sorted(frame["date"].tolist())
    assert len(frame) == 2
    assert frame["open"].dtype.kind in {"f", "i"}


def test_load_ohlcv_raises_for_missing_required_columns(tmp_path) -> None:
    input_path = tmp_path / "raw.csv"
    pd.DataFrame({"date": ["2024-01-01"], "open": [100]}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Missing required OHLCV columns"):
        load_ohlcv(input_path, ["date", "open", "high", "low", "close", "volume"])


def test_create_sequences_builds_lstm_windows() -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [1, 2, 3, 4, 5],
            "feature_b": [10, 20, 30, 40, 50],
            "target": [0, 1, 0, 1, 1],
        }
    )

    sequences, labels = create_sequences(
        frame,
        feature_columns=["feature_a", "feature_b"],
        target_column="target",
        sequence_length=3,
    )

    assert sequences.shape == (2, 3, 2)
    assert labels.tolist() == [1, 1]
    assert sequences[0, :, 0].tolist() == [1, 2, 3]

