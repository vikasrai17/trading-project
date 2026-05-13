from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_lstm_attention.backtesting import run_backtest
from trading_lstm_attention.config import load_config
from trading_lstm_attention.inference import DirectionPredictor


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "ohlcv_processed.csv"
DEFAULT_PREDICTION_PATH = ROOT / "artifacts" / "reports" / "predictions.csv"


st.set_page_config(
    page_title="Stock Direction Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6e8ee;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        color: #475569;
    }
    .dashboard-title {
        font-size: 1.7rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .dashboard-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


@st.cache_resource(show_spinner=False)
def load_predictor(config_path: str, checkpoint_path: str) -> DirectionPredictor:
    return DirectionPredictor(load_config(config_path), checkpoint_path)


def normalize_uploaded_file(uploaded_file) -> pd.DataFrame | None:
    if uploaded_file is None:
        return None
    frame = pd.read_csv(uploaded_file)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def available_tickers(frame: pd.DataFrame) -> list[str]:
    if "symbol" not in frame.columns:
        return ["Single asset"]
    return sorted(frame["symbol"].dropna().astype(str).unique().tolist())


def filter_ticker(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if ticker == "Single asset" or "symbol" not in frame.columns:
        return frame.sort_values("date").reset_index(drop=True)
    return frame.loc[frame["symbol"].astype(str) == ticker].sort_values("date").reset_index(drop=True)


def confidence_label(probability: float) -> tuple[str, float]:
    confidence = max(probability, 1 - probability)
    if confidence >= 0.7:
        return "High", confidence
    if confidence >= 0.58:
        return "Moderate", confidence
    return "Low", confidence


def probability_gauge(probability: float, threshold: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"valueformat": ".1%"},
            gauge={
                "axis": {"range": [0, 1], "tickformat": ".0%"},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, threshold], "color": "#36495d"},
                    {"range": [threshold, 1], "color": "#758eaf"},
                ],
                "threshold": {"line": {"color": "#111827", "width": 3}, "value": threshold},
            },
        )
    )
    figure.update_layout(height=260, margin={"l": 20, "r": 20, "t": 30, "b": 10})
    return figure


def price_chart(frame: pd.DataFrame, title: str) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["close"],
            mode="lines",
            name="Close",
            line={"color": "#0f172a", "width": 2},
        )
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=360,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title=None,
        yaxis_title="Close",
    )
    return figure


def probability_chart(frame: pd.DataFrame, threshold: float) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["probability_up"],
            mode="lines",
            name="Probability up",
            line={"color": "#2563eb", "width": 2},
        )
    )
    figure.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#111827",
        annotation_text="Signal threshold",
        annotation_position="top left",
    )
    figure.update_layout(
        title="Model Probability",
        template="plotly_white",
        height=360,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title=None,
        yaxis_title="Probability",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1],
    )
    return figure


def cumulative_return_chart(equity_curve: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=equity_curve["date"],
            y=equity_curve["cumulative_return"],
            mode="lines",
            name="Strategy",
            line={"color": "#16a34a", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=equity_curve["date"],
            y=equity_curve["benchmark_cumulative_return"],
            mode="lines",
            name="Buy and hold",
            line={"color": "#64748b", "width": 2},
        )
    )
    figure.update_layout(
        title="Cumulative Returns",
        template="plotly_white",
        height=420,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title=None,
        yaxis_title="Return",
        yaxis_tickformat=".0%",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return figure


def drawdown_chart(equity_curve: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=equity_curve["date"],
            y=equity_curve["drawdown"],
            mode="lines",
            name="Strategy drawdown",
            fill="tozeroy",
            line={"color": "#dc2626", "width": 1.8},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=equity_curve["date"],
            y=equity_curve["benchmark_drawdown"],
            mode="lines",
            name="Benchmark drawdown",
            line={"color": "#94a3b8", "width": 1.5},
        )
    )
    figure.update_layout(
        title="Drawdown",
        template="plotly_white",
        height=320,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title=None,
        yaxis_title="Drawdown",
        yaxis_tickformat=".0%",
    )
    return figure


def metric_delta(strategy_value: float, benchmark_value: float) -> str:
    return f"{strategy_value - benchmark_value:+.2%}"


config = load_config(CONFIG_PATH)

st.sidebar.header("Controls")
data_source = st.sidebar.radio("Dataset", ["Project file", "Upload CSV"], horizontal=True)
uploaded = st.sidebar.file_uploader("CSV file", type=["csv"], disabled=data_source == "Project file")
checkpoint_text = st.sidebar.text_input(
    "Checkpoint",
    str(Path("models") / "checkpoints" / config.training.checkpoint_filename),
)
threshold = st.sidebar.slider(
    "Signal threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(config.backtest.probability_threshold),
    step=0.01,
)
initial_cash = st.sidebar.number_input(
    "Initial cash",
    min_value=1000,
    value=int(config.backtest.initial_cash),
    step=1000,
)
transaction_cost = st.sidebar.number_input(
    "Transaction cost bps",
    min_value=0,
    value=int(config.backtest.transaction_cost_bps),
    step=1,
)

if data_source == "Upload CSV":
    data = normalize_uploaded_file(uploaded)
else:
    default_path = DEFAULT_PREDICTION_PATH if DEFAULT_PREDICTION_PATH.exists() else DEFAULT_DATA_PATH
    data = read_csv(default_path) if default_path.exists() else None

st.markdown('<div class="dashboard-title">Stock Direction Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dashboard-subtitle">LSTM + Attention prediction, confidence, and strategy performance.</div>',
    unsafe_allow_html=True,
)

if data is None or data.empty:
    st.info("Load a CSV or generate project data to start the dashboard.")
    st.stop()

required_market_columns = {"date", "close"}
missing_market_columns = required_market_columns - set(data.columns)
if missing_market_columns:
    st.error(f"Missing required columns: {sorted(missing_market_columns)}")
    st.stop()

ticker = st.sidebar.selectbox("Ticker", available_tickers(data))
view = filter_ticker(data, ticker)

if len(view) == 0:
    st.warning("No rows available for the selected ticker.")
    st.stop()

header_left, header_right = st.columns([2, 1])
with header_left:
    st.plotly_chart(price_chart(view, f"{ticker} Close Price"), use_container_width=True)
with header_right:
    latest_close = view["close"].iloc[-1]
    latest_date = view["date"].iloc[-1].date() if "date" in view.columns else "N/A"
    close_return = view["close"].pct_change().iloc[-1] if len(view) > 1 else 0
    st.metric("Latest Close", f"{latest_close:,.2f}", f"{close_return:+.2%}")
    st.metric("As Of", str(latest_date))
    st.metric("Rows", f"{len(view):,}")

prediction_frame = None
latest_probability = None

if "probability_up" in view.columns:
    prediction_frame = view.copy()
    latest_probability = float(prediction_frame["probability_up"].iloc[-1])
else:
    checkpoint_path = ROOT / checkpoint_text
    if checkpoint_path.exists() and {"open", "high", "low", "close", "volume"}.issubset(view.columns):
        temp_path = ROOT / "artifacts" / "reports" / "streamlit_latest_input.csv"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        view.to_csv(temp_path, index=False)
        try:
            predictor = load_predictor(str(CONFIG_PATH), str(checkpoint_path))
            prediction_frame = predictor.predict_file(temp_path)
            latest_probability = float(prediction_frame["probability_up"].iloc[0])
        except Exception as exc:
            st.warning(f"Prediction unavailable: {exc}")

st.subheader("Prediction")
prediction_cols = st.columns([1, 1, 2])
if latest_probability is not None:
    label, confidence = confidence_label(latest_probability)
    direction = "Up" if latest_probability >= 0.5 else "Down or flat"
    prediction_cols[0].metric("Next-Day Direction", direction)
    prediction_cols[1].metric("Model Confidence", label, f"{confidence:.1%}")
    with prediction_cols[2]:
        st.plotly_chart(probability_gauge(latest_probability, threshold), use_container_width=True)
else:
    prediction_cols[0].metric("Next-Day Direction", "Unavailable")
    prediction_cols[1].metric("Model Confidence", "Unavailable")
    prediction_cols[2].info("Provide `probability_up` values or a trained checkpoint with OHLCV data.")

if "probability_up" in view.columns:
    st.plotly_chart(probability_chart(view, threshold), use_container_width=True)

if {"probability_up", "close"}.issubset(view.columns):
    result = run_backtest(
        frame=view,
        probability_column="probability_up",
        threshold=threshold,
        initial_cash=float(initial_cash),
        transaction_cost_bps=float(transaction_cost),
        annualization_factor=config.backtest.annualization_factor,
        allow_short=config.backtest.allow_short,
    )

    st.subheader("Backtesting")
    metric_one, metric_two, metric_three, metric_four = st.columns(4)
    metric_one.metric(
        "Total Return",
        f"{result.metrics.total_return:.2%}",
        metric_delta(result.metrics.total_return, result.metrics.benchmark_total_return),
    )
    metric_two.metric("Sharpe Ratio", f"{result.metrics.sharpe_ratio:.2f}")
    metric_three.metric("Max Drawdown", f"{result.metrics.max_drawdown:.2%}")
    metric_four.metric("Trades", f"{result.metrics.trades:,}", f"Win rate {result.metrics.win_rate:.1%}")

    st.plotly_chart(cumulative_return_chart(result.equity_curve), use_container_width=True)
    st.plotly_chart(drawdown_chart(result.equity_curve), use_container_width=True)

    with st.expander("Backtest Results"):
        st.dataframe(result.equity_curve.tail(100), use_container_width=True)
else:
    st.subheader("Backtesting")
    st.info("Historical `probability_up` values are required for cumulative return and metric charts.")

with st.expander("Input Data"):
    st.dataframe(view.tail(200), use_container_width=True)
