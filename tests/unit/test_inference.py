import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from trading_lstm_attention.config import load_config
from trading_lstm_attention.features import build_features
from trading_lstm_attention.inference import DirectionPredictor
from trading_lstm_attention.models import build_lstm_attention_model


def _synthetic_ohlcv(rows: int = 90) -> pd.DataFrame:
    close = pd.Series(range(100, 100 + rows), dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=rows),
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": range(1_000_000, 1_000_000 + rows),
        }
    )


def test_direction_predictor_runs_end_to_end_with_checkpoint(tmp_path) -> None:
    config = load_config("configs/config.yaml")
    raw = _synthetic_ohlcv()
    input_path = tmp_path / "ohlcv.csv"
    checkpoint_path = tmp_path / "checkpoint.pt"
    raw.to_csv(input_path, index=False)

    featured, feature_columns = build_features(raw, config.features, config.data)
    scaler = StandardScaler()
    scaler.fit(featured[feature_columns])
    model = build_lstm_attention_model(config, input_size=len(feature_columns))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "scaler": scaler,
            "model_config": model.mlflow_params(),
            "config": config.model_dump(),
        },
        checkpoint_path,
    )

    prediction = DirectionPredictor(config, checkpoint_path).predict_file(input_path)

    assert list(prediction.columns) == [
        "as_of_date",
        "probability_up",
        "predicted_direction",
        "mean_attention",
    ]
    assert 0 <= prediction["probability_up"].iloc[0] <= 1
    assert prediction["predicted_direction"].iloc[0] in {0, 1}
    assert prediction["mean_attention"].iloc[0] > 0

