from pathlib import Path

import pandas as pd


def load_ohlcv(path: str | Path, required_columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    normalized = {column: column.lower().strip() for column in frame.columns}
    frame = frame.rename(columns=normalized)

    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").reset_index(drop=True)
    numeric_columns = ["open", "high", "low", "close", "volume"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    return frame.dropna(subset=numeric_columns)

