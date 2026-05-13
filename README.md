# LSTM + Attention Stock Direction Prediction

Production-style deep learning system for predicting next-day stock price direction from OHLCV market data, tracking experiments with MLflow, and evaluating trading performance through walk-forward backtesting.

## Business Problem

Short-horizon equity prediction is noisy, path-dependent, and expensive to evaluate incorrectly. A model that looks accurate in isolation can still fail after transaction costs, signal delay, and drawdowns.

This project frames the problem as binary classification:

```text
target = 1 if next close > current close else 0
```

The system is designed to answer three practical questions:

- Can historical OHLCV patterns predict the next trading day's direction better than chance?
- Do model probabilities translate into a usable long/flat trading strategy after costs?
- Which experiments, features, and hyperparameters produce stable validation and backtest results?

## Architecture

```text
trading-project/
├── configs/                    # YAML configuration
├── data/
│   ├── raw/                    # yfinance/vendor OHLCV extracts
│   ├── interim/                # cleaned intermediate data
│   ├── processed/              # model-ready datasets and features
│   └── external/               # calendars, fundamentals, macro data
├── src/trading_lstm_attention/
│   ├── backtesting/            # strategy simulation and walk-forward engine
│   ├── cli/                    # Typer CLI commands
│   ├── config/                 # Pydantic YAML settings
│   ├── data/                   # ingestion, loading, sequence datasets
│   ├── features/               # technical indicator feature engineering
│   ├── inference/              # checkpoint-based prediction pipeline
│   ├── models/                 # PyTorch LSTM + Attention model
│   ├── pipelines/              # training and evaluation pipelines
│   └── utils/                  # logging and reproducibility
├── models/checkpoints/         # trained model checkpoints
├── artifacts/                  # MLflow runs, reports, plots
├── deployment/
│   ├── api/                    # FastAPI inference service
│   ├── docker/                 # Docker assets
│   └── streamlit/              # dashboard
├── notebooks/                  # research notebooks
└── tests/                      # pytest suite
```

## Workflow

1. Ingest OHLCV data from yfinance.
2. Save raw files under `data/raw/`.
3. Create normalized processed datasets under `data/processed/`.
4. Engineer technical features: rolling returns, moving averages, RSI, MACD, volatility, and lags.
5. Convert tabular features into fixed-length LSTM sequences.
6. Train the PyTorch LSTM + Attention classifier.
7. Track params, metrics, checkpoints, and artifacts in MLflow.
8. Generate predictions and evaluate classification quality.
9. Backtest long/flat trading logic against buy-and-hold.
10. Inspect outputs in the Streamlit dashboard.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

Run tests:

```bash
python3 -m pytest
```

Expected test status:

```text
23 passed
```

## Configuration

All main settings live in [configs/config.yaml](configs/config.yaml):

- ticker symbols and yfinance dates
- feature windows
- model dimensions
- training hyperparameters
- early stopping
- MLflow experiment naming
- backtesting assumptions
- artifact paths

Example:

```yaml
mlflow:
  tracking_uri: artifacts/mlflow
  experiment_name: lstm-attention-direction
  run_name: lstm_attention_train

backtest:
  initial_cash: 100000
  transaction_cost_bps: 5
  probability_threshold: 0.55
```

## CLI Usage

Ingest market data:

```bash
trading-lstm ingest --config configs/config.yaml
```

Override tickers:

```bash
trading-lstm ingest --config configs/config.yaml --ticker AAPL --ticker MSFT
```

Generate features:

```bash
trading-lstm features \
  --config configs/config.yaml \
  --input data/processed/ohlcv_processed.csv \
  --output data/processed/features.csv
```

Train:

```bash
trading-lstm train \
  --config configs/config.yaml \
  --input data/raw/AAPL_ohlcv_raw.csv
```

Predict:

```bash
trading-lstm predict \
  --config configs/config.yaml \
  --input data/raw/AAPL_ohlcv_raw.csv \
  --checkpoint models/checkpoints/lstm_attention_best.pt \
  --output artifacts/reports/predictions.csv
```

Evaluate:

```bash
trading-lstm evaluate \
  --config configs/config.yaml \
  --predictions artifacts/reports/predictions.csv
```

Backtest:

```bash
trading-lstm backtest \
  --config configs/config.yaml \
  --predictions artifacts/reports/predictions.csv \
  --output-dir artifacts/reports
```

## MLflow Usage

Training logs to the local MLflow store configured in YAML:

```text
artifacts/mlflow
```

Start the MLflow UI:

```bash
mlflow ui --backend-store-uri artifacts/mlflow
```

Then open:

```text
http://127.0.0.1:5000
```

Tracked items include:

- model architecture parameters
- training hyperparameters
- train and validation loss
- accuracy, precision, recall, F1, ROC-AUC
- best validation loss and best epoch
- feature column manifest
- full config snapshot
- confusion matrix
- PyTorch model artifact
- serialized checkpoint

## Model

The model is a reusable PyTorch binary classifier:

- LSTM encoder over OHLCV-derived feature sequences
- temporal attention over sequence steps
- dropout support
- configurable hidden size, layers, sequence length, and bidirectionality
- sigmoid probability for next-day upward direction
- GPU support through PyTorch device selection

The checkpoint stores:

- model weights
- scaler
- feature columns
- model config
- training metrics

## Backtesting

The backtesting engine evaluates whether model probabilities survive trading assumptions.

Core logic:

- Convert `probability_up` into a signal using `probability_threshold`.
- Use long/flat positions by default.
- Shift positions by one bar to avoid lookahead bias.
- Apply transaction costs on position changes.
- Compare strategy performance with buy-and-hold.

Metrics:

- total return
- benchmark total return
- excess return
- annualized return
- Sharpe ratio
- maximum drawdown
- benchmark drawdown
- trade count
- win rate

Outputs:

```text
artifacts/reports/backtest_results.csv
artifacts/reports/backtest_metrics.json
artifacts/reports/backtest_equity.html
```

The engine also includes walk-forward support through a retraining/prediction callback interface.

## Performance Metrics

Classification metrics are produced by `trading-lstm evaluate`:

| Metric | Description |
| --- | --- |
| Accuracy | Fraction of correct up/down predictions |
| Precision | Share of predicted-up days that were actually up |
| Recall | Share of actual-up days captured by the model |
| F1 | Harmonic mean of precision and recall |
| ROC-AUC | Ranking quality of predicted probabilities |

Backtesting metrics are produced by `trading-lstm backtest`:

| Metric | Description |
| --- | --- |
| Total return | Strategy cumulative return |
| Benchmark return | Buy-and-hold cumulative return |
| Excess return | Strategy return minus benchmark return |
| Sharpe ratio | Risk-adjusted daily return, annualized |
| Max drawdown | Worst peak-to-trough decline |
| Trades | Number of position changes |
| Win rate | Share of invested days with positive strategy return |

Performance depends on ticker, date range, features, threshold, costs, and retraining design. Do not treat default results as production trading evidence without robust validation.

## Streamlit Dashboard

Run:

```bash
streamlit run deployment/streamlit/app.py
```

Dashboard capabilities:

- stock ticker selection
- latest prediction display
- model confidence gauge
- probability chart
- close price chart
- cumulative return chart
- drawdown chart
- backtesting metrics
- input data inspection

## Screenshots

Add screenshots after running the dashboard:

```text
docs/screenshots/dashboard_overview.png
docs/screenshots/probability_chart.png
docs/screenshots/backtest_metrics.png
docs/screenshots/mlflow_experiment.png
```

Suggested README embeds:

```markdown
![Dashboard overview](docs/screenshots/dashboard_overview.png)
![Probability chart](docs/screenshots/probability_chart.png)
![Backtest metrics](docs/screenshots/backtest_metrics.png)
![MLflow experiment](docs/screenshots/mlflow_experiment.png)
```

## Deployment

### Streamlit

```bash
streamlit run deployment/streamlit/app.py
```

### FastAPI

```bash
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

### Docker

```bash
docker compose -f deployment/docker/docker-compose.yml up --build
```

The Docker setup mounts:

- `data/`
- `models/`
- `artifacts/`

so local datasets, checkpoints, and outputs persist outside the container.

## Data Contract

Raw OHLCV CSV input should contain:

```text
date,open,high,low,close,volume
```

Multi-ticker processed files may also include:

```text
symbol
```

Prediction/backtest files should contain:

```text
date,close,probability_up
```

Evaluation files should contain either:

```text
probability_up,target
```

or:

```text
date,close,probability_up
```

When `target` is missing, the evaluator derives next-day direction from `close`.

## Testing

```bash
python3 -m pytest
```

Coverage includes:

- preprocessing
- yfinance ingestion normalization
- feature engineering
- model forward pass
- inference pipeline
- evaluation metrics
- backtesting calculations
- config loading

## Project Status

This repository is a production-style ML system scaffold. It is suitable for experimentation, architecture review, and extension toward production workflows. Before live trading use, add broker integration controls, market calendar handling, survivorship-bias checks, slippage modeling, monitoring, risk limits, and independent validation.

