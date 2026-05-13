from pathlib import Path

import pandas as pd
import torch

from trading_lstm_attention.config import AppConfig
from trading_lstm_attention.data.loader import load_ohlcv
from trading_lstm_attention.features import build_features
from trading_lstm_attention.models import build_lstm_attention_model, resolve_torch_device


class DirectionPredictor:
    def __init__(self, config: AppConfig, checkpoint_path: str | Path) -> None:
        self.config = config
        self.device = resolve_torch_device(config.training.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.feature_columns = checkpoint["feature_columns"]
        self.scaler = checkpoint["scaler"]
        self.model = build_lstm_attention_model(config, input_size=len(self.feature_columns)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict_file(self, input_path: str | Path) -> pd.DataFrame:
        raw = load_ohlcv(input_path, self.config.data.required_columns)
        featured, _ = build_features(raw, self.config.features, self.config.data)
        featured[self.feature_columns] = self.scaler.transform(featured[self.feature_columns])

        window = featured[self.feature_columns].tail(self.config.data.sequence_length)
        if len(window) < self.config.data.sequence_length:
            raise ValueError("Not enough rows to build the configured inference sequence.")

        tensor = torch.tensor(window.to_numpy(), dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, attention = self.model(tensor)
            probability = torch.sigmoid(logits).item()

        return pd.DataFrame(
            [
                {
                    "as_of_date": featured["date"].iloc[-1],
                    "probability_up": probability,
                    "predicted_direction": int(probability >= 0.5),
                    "mean_attention": float(attention.mean().item()),
                }
            ]
        )
