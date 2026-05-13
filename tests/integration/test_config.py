from trading_lstm_attention.config import load_config


def test_load_config() -> None:
    config = load_config("configs/config.yaml")

    assert config.project.name == "trading-lstm-attention"
    assert config.data.sequence_length == 30

