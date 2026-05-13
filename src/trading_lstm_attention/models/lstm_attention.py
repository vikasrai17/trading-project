from dataclasses import asdict, dataclass

import torch
from torch import nn

from trading_lstm_attention.config import AppConfig


@dataclass(frozen=True)
class LSTMAttentionModelConfig:
    input_size: int
    hidden_size: int
    num_layers: int
    dropout: float
    sequence_length: int
    bidirectional: bool = False


class TemporalAttention(nn.Module):
    """Learn a normalized importance weight for each timestep in a sequence."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention_scores = self.score(encoded)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context = torch.sum(attention_weights * encoded, dim=1)
        return context, attention_weights


class LSTMAttentionClassifier(nn.Module):
    """LSTM + temporal attention binary classifier for next-day direction."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        sequence_length: int | None = None,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.model_config = LSTMAttentionModelConfig(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            sequence_length=sequence_length or 0,
            bidirectional=bidirectional,
        )
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.attention = TemporalAttention(lstm_output_size)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_output_size),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    @property
    def expected_sequence_length(self) -> int | None:
        return self.model_config.sequence_length or None

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _validate_inputs(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 3:
            raise ValueError("Expected input tensor with shape [batch, sequence_length, features].")
        if inputs.shape[-1] != self.model_config.input_size:
            raise ValueError(
                f"Expected {self.model_config.input_size} features, received {inputs.shape[-1]}."
            )
        expected_length = self.expected_sequence_length
        if expected_length is not None and inputs.shape[1] != expected_length:
            raise ValueError(f"Expected sequence length {expected_length}, received {inputs.shape[1]}.")

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_inputs(inputs)
        encoded, _ = self.lstm(inputs)
        context, attention_weights = self.attention(encoded)
        logits = self.classifier(context)
        return logits, attention_weights

    def predict_proba(self, inputs: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits, _ = self(inputs.to(self.device))
            return torch.sigmoid(logits)

    def mlflow_params(self) -> dict[str, int | float | bool]:
        return asdict(self.model_config)

    def input_example(self, batch_size: int = 1) -> torch.Tensor:
        sequence_length = self.expected_sequence_length or 1
        return torch.zeros(batch_size, sequence_length, self.model_config.input_size)


def resolve_torch_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_lstm_attention_model(
    config: AppConfig,
    input_size: int | None = None,
) -> LSTMAttentionClassifier:
    return LSTMAttentionClassifier(
        input_size=input_size or config.model.input_size,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        sequence_length=config.data.sequence_length,
        bidirectional=config.model.bidirectional,
    )

