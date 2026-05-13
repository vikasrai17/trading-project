import torch
import pytest

from trading_lstm_attention.models import LSTMAttentionClassifier, resolve_torch_device


def test_lstm_attention_forward_shape() -> None:
    model = LSTMAttentionClassifier(
        input_size=8,
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        sequence_length=30,
    )
    logits, attention = model(torch.randn(4, 30, 8))

    assert logits.shape == (4, 1)
    assert attention.shape == (4, 30, 1)
    assert torch.allclose(attention.sum(dim=1), torch.ones(4, 1), atol=1e-6)


def test_lstm_attention_predict_proba_shape_and_range() -> None:
    model = LSTMAttentionClassifier(
        input_size=8,
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        sequence_length=30,
    )

    probabilities = model.predict_proba(torch.randn(4, 30, 8))

    assert probabilities.shape == (4, 1)
    assert torch.all((probabilities >= 0) & (probabilities <= 1))


def test_lstm_attention_validates_sequence_length() -> None:
    model = LSTMAttentionClassifier(
        input_size=8,
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        sequence_length=30,
    )

    with pytest.raises(ValueError, match="Expected sequence length 30"):
        model(torch.randn(4, 20, 8))


def test_model_exports_mlflow_params() -> None:
    model = LSTMAttentionClassifier(
        input_size=8,
        hidden_size=16,
        num_layers=1,
        dropout=0.1,
        sequence_length=30,
    )

    params = model.mlflow_params()

    assert params["input_size"] == 8
    assert params["sequence_length"] == 30


def test_resolve_torch_device_auto_returns_torch_device() -> None:
    assert isinstance(resolve_torch_device("auto"), torch.device)
