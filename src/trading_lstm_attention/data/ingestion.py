import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trading_lstm_attention.config import AppConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    raw_files: list[Path]
    processed_file: Path
    rows: int
    tickers: list[str]


def _download_ticker(
    ticker: str,
    start_date: str,
    end_date: str | None,
    interval: str,
    auto_adjust: bool,
) -> pd.DataFrame:
    import yfinance as yf

    LOGGER.info("Downloading %s from yfinance", ticker)
    frame = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
    )
    if frame.empty:
        raise ValueError(f"No OHLCV data returned for ticker {ticker}")
    return frame


def _normalize_ohlcv(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    normalized = frame.copy()
    if isinstance(normalized.columns, pd.MultiIndex):
        normalized.columns = normalized.columns.get_level_values(0)

    normalized = normalized.reset_index()
    normalized.columns = [str(column).lower().replace(" ", "_") for column in normalized.columns]
    normalized = normalized.rename(columns={"datetime": "date", "adj_close": "adjusted_close"})

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = sorted(set(required) - set(normalized.columns))
    if missing:
        raise ValueError(f"Ticker {ticker} is missing required columns after normalization: {missing}")

    normalized["symbol"] = ticker.upper()
    normalized["date"] = pd.to_datetime(normalized["date"]).dt.tz_localize(None)
    normalized = normalized.sort_values("date").reset_index(drop=True)
    return normalized


def _build_processed_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    processed = frame.copy()
    processed = processed.drop_duplicates(subset=["symbol", "date"]).sort_values(["symbol", "date"])
    numeric_columns = ["open", "high", "low", "close", "volume"]
    processed[numeric_columns] = processed[numeric_columns].apply(pd.to_numeric, errors="coerce")
    processed = processed.dropna(subset=["date", "symbol", *numeric_columns])
    return processed[["date", "symbol", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def run_ingestion(config: AppConfig) -> IngestionResult:
    raw_dir = Path(config.paths.raw_data)
    processed_dir = Path(config.paths.processed_data)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_files: list[Path] = []
    normalized_frames: list[pd.DataFrame] = []

    for ticker in config.ingestion.tickers:
        symbol = ticker.upper().strip()
        downloaded = _download_ticker(
            ticker=symbol,
            start_date=config.ingestion.start_date,
            end_date=config.ingestion.end_date,
            interval=config.ingestion.interval,
            auto_adjust=config.ingestion.auto_adjust,
        )
        normalized = _normalize_ohlcv(downloaded, symbol)
        raw_path = raw_dir / config.ingestion.raw_filename_template.format(ticker=symbol)
        normalized.to_csv(raw_path, index=False)
        LOGGER.info("Saved raw %s data to %s", symbol, raw_path)
        raw_files.append(raw_path)
        normalized_frames.append(normalized)

    processed = _build_processed_dataset(pd.concat(normalized_frames, ignore_index=True))
    processed_path = processed_dir / config.ingestion.processed_filename
    processed.to_csv(processed_path, index=False)
    LOGGER.info("Saved processed OHLCV dataset with %s rows to %s", len(processed), processed_path)

    return IngestionResult(
        raw_files=raw_files,
        processed_file=processed_path,
        rows=len(processed),
        tickers=[ticker.upper().strip() for ticker in config.ingestion.tickers],
    )

