import pandas as pd

from trading_lstm_attention.pipelines import evaluate_predictions, save_evaluation_result


def test_evaluate_predictions_with_explicit_target() -> None:
    frame = pd.DataFrame(
        {
            "probability_up": [0.8, 0.2, 0.7, 0.4],
            "target": [1, 0, 1, 0],
        }
    )

    result = evaluate_predictions(frame, threshold=0.5)

    assert result.metrics["accuracy"] == 1.0
    assert result.metrics["roc_auc"] == 1.0
    assert result.confusion_matrix.loc["actual_up", "predicted_up"] == 2


def test_evaluate_predictions_derives_target_from_close() -> None:
    frame = pd.DataFrame(
        {
            "close": [100, 101, 99, 102],
            "probability_up": [0.6, 0.4, 0.8, 0.5],
        }
    )

    result = evaluate_predictions(frame, threshold=0.5)

    assert result.metrics["rows"] == 3
    assert set(result.confusion_matrix.columns) == {"predicted_down", "predicted_up"}


def test_save_evaluation_result(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "probability_up": [0.8, 0.2],
            "target": [1, 0],
        }
    )
    result = evaluate_predictions(frame, threshold=0.5)

    metrics_path, confusion_path = save_evaluation_result(result, tmp_path)

    assert metrics_path.exists()
    assert confusion_path.exists()
