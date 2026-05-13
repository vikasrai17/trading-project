import logging
from pathlib import Path

import numpy as np
import pandas as pd

from trading_lstm_attention.config import AppConfig
from trading_lstm_attention.config.settings import DataConfig, FeatureConfig

LOGGER = logging.getLogger(__name__)


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.mask((loss == 0) & (gain > 0), 100).mask((loss == 0) & (gain == 0), 50)


def add_price_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
    df["open_close_range"] = (df["close"] - df["open"]) / df["open"]
    df["volume_change"] = df["volume"].pct_change()
    columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "high_low_range",
        "open_close_range",
        "volume_change",
    ]
    return df, columns


def add_rolling_returns(
    frame: pd.DataFrame,
    windows: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    columns: list[str] = []
    for window in windows:
        return_column = f"return_{window}d"
        log_return_column = f"log_return_{window}d"
        df[return_column] = df["close"].pct_change(window)
        df[log_return_column] = np.log(df["close"] / df["close"].shift(window))
        columns.extend([return_column, log_return_column])
    return df, columns


def add_moving_averages(
    frame: pd.DataFrame,
    windows: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    columns: list[str] = []
    for window in windows:
        sma_column = f"sma_{window}"
        ema_column = f"ema_{window}"
        df[sma_column] = df["close"].rolling(window).mean() / df["close"] - 1
        df[ema_column] = df["close"].ewm(span=window, adjust=False).mean() / df["close"] - 1
        columns.extend([sma_column, ema_column])
    return df, columns


def add_rsi(frame: pd.DataFrame, window: int) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    column = f"rsi_{window}"
    df[column] = _rsi(df["close"], window)
    return df, [column]


def add_macd(
    frame: pd.DataFrame,
    fast_span: int,
    slow_span: int,
    signal_span: int,
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    fast_ema = df["close"].ewm(span=fast_span, adjust=False).mean()
    slow_ema = df["close"].ewm(span=slow_span, adjust=False).mean()
    df["macd"] = fast_ema - slow_ema
    df["macd_signal"] = df["macd"].ewm(span=signal_span, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    return df, ["macd", "macd_signal", "macd_hist"]


def add_volatility_features(
    frame: pd.DataFrame,
    windows: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    columns: list[str] = []
    base_return = df["close"].pct_change()
    downside_return = base_return.clip(upper=0)
    for window in windows:
        volatility_column = f"volatility_{window}"
        downside_column = f"downside_volatility_{window}"
        df[volatility_column] = base_return.rolling(window).std()
        df[downside_column] = downside_return.rolling(window).std()
        columns.extend([volatility_column, downside_column])
    return df, columns


def add_lag_features(
    frame: pd.DataFrame,
    lag_periods: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    columns: list[str] = []
    for lag in lag_periods:
        close_column = f"close_return_lag_{lag}"
        volume_column = f"volume_change_lag_{lag}"
        df[close_column] = df["close"].pct_change().shift(lag)
        df[volume_column] = df["volume"].pct_change().shift(lag)
        columns.extend([close_column, volume_column])
    return df, columns


def add_direction_target(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = frame.copy()
    df["future_close"] = df["close"].shift(-horizon)
    df["target"] = (df["future_close"] > df["close"]).astype(int)
    return df


def _build_single_symbol_features(
    frame: pd.DataFrame,
    feature_config: FeatureConfig,
    data_config: DataConfig,
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.sort_values(data_config.date_column).copy()
    feature_columns: list[str] = []

    for add_features, args in [
        (add_price_features, ()),
        (add_rolling_returns, (feature_config.rolling_return_windows,)),
        (add_moving_averages, (feature_config.moving_average_windows,)),
        (add_rsi, (feature_config.rsi_window,)),
        (
            add_macd,
            (
                feature_config.macd_fast_span,
                feature_config.macd_slow_span,
                feature_config.macd_signal_span,
            ),
        ),
        (add_volatility_features, (feature_config.volatility_windows,)),
        (add_lag_features, (feature_config.lag_periods,)),
    ]:
        df, columns = add_features(df, *args)
        feature_columns.extend(columns)

    df = add_direction_target(df, data_config.target_horizon)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    df = df.drop(columns=["future_close"])
    return df, feature_columns


def build_features(
    frame: pd.DataFrame,
    feature_config: FeatureConfig,
    data_config: DataConfig,
) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    if data_config.date_column in df.columns:
        df[data_config.date_column] = pd.to_datetime(df[data_config.date_column])

    symbol_column = data_config.symbol_column
    if symbol_column in df.columns:
        feature_frames: list[pd.DataFrame] = []
        feature_columns: list[str] | None = None
        for _, symbol_frame in df.groupby(symbol_column, sort=False):
            engineered, columns = _build_single_symbol_features(
                symbol_frame,
                feature_config,
                data_config,
            )
            feature_frames.append(engineered)
            feature_columns = columns
        if not feature_frames:
            return pd.DataFrame(), feature_columns or []
        combined = pd.concat(feature_frames, ignore_index=True)
        combined = combined.sort_values([symbol_column, data_config.date_column]).reset_index(drop=True)
        return combined, feature_columns or []

    return _build_single_symbol_features(df, feature_config, data_config)


def save_feature_dataset(
    frame: pd.DataFrame,
    feature_columns: list[str],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    metadata_path = path.with_suffix(".features.txt")
    metadata_path.write_text("\n".join(feature_columns) + "\n", encoding="utf-8")
    LOGGER.info("Saved feature dataset to %s", path)
    LOGGER.info("Saved feature column manifest to %s", metadata_path)
    return path


def run_feature_engineering(
    config: AppConfig,
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> tuple[Path, list[str], int]:
    frame = pd.read_csv(input_path)
    features, feature_columns = build_features(frame, config.features, config.data)
    target_path = Path(output_path) if output_path else Path(config.paths.processed_data) / "features.csv"
    saved_path = save_feature_dataset(features, feature_columns, target_path)
    return saved_path, feature_columns, len(features)

