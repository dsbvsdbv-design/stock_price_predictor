import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

# ----------------------------------------------------------------------
# Page config + styling (matches the resume predictor app's look)
# ----------------------------------------------------------------------
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0f1117 0%, #14161f 100%); }
    h1, h2, h3 { color: #f5f5f7 !important; }
    .subtitle { color: #9ba3af; font-size: 1.05rem; margin-top: -10px; }
    .pred-card {
        background: linear-gradient(135deg, #6d5bff 0%, #4361ee 100%);
        padding: 28px 32px; border-radius: 18px; text-align: center;
        box-shadow: 0 8px 24px rgba(67,97,238,0.35);
    }
    .pred-card h2 { color: white !important; margin: 0; font-size: 2rem; }
    .pred-card p { color: #e4e6ff; margin: 4px 0 0 0; font-size: 1rem; }
    .metric-box {
        background: #1b1e2b; border: 1px solid #2a2e3f; border-radius: 12px;
        padding: 16px; text-align: center;
    }
    .metric-box h3 { color: #6d5bff !important; margin: 0; font-size: 1.6rem; }
    .metric-box p { color: #9ba3af; margin: 0; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Stock Price Predictor")
st.markdown(
    '<p class="subtitle">Deep Learning (3-layer LSTM) — pick any stock ticker, '
    "train a model on its real historical price history, and forecast future closing prices.</p>",
    unsafe_allow_html=True,
)
st.caption(
    "⚠️ Educational project only — not financial advice. Stock prices are inherently "
    "unpredictable; this demonstrates an LSTM time-series pipeline, not a trading signal."
)
st.write("")

POPULAR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META",
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "TATAMOTORS.NS",
]

# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model Settings")

    ticker_mode = st.radio("Ticker", ["Choose from list", "Type custom symbol"])
    if ticker_mode == "Choose from list":
        ticker = st.selectbox("Stock ticker", POPULAR_TICKERS)
    else:
        ticker = st.text_input("Enter ticker symbol (Yahoo Finance format)", value="AAPL").strip().upper()

    default_start = datetime.date(2015, 1, 1)
    default_end = datetime.date.today()
    start_date = st.date_input("Start date", value=default_start)
    end_date = st.date_input("End date", value=default_end)

    time_steps = st.slider("Lookback window (days)", 20, 100, 60, step=10)
    epochs = st.slider("Training epochs", 5, 50, 20, step=5)
    forecast_days = st.slider("Days to forecast into the future", 1, 30, 7)

    train_clicked = st.button("🚀 Train Model & Predict", type="primary", use_container_width=True)


# ----------------------------------------------------------------------
# Cached training function — re-runs only when the params actually change
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_lstm(ticker, start_date, end_date, time_steps, epochs):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping

    df = yf.download(ticker, start=str(start_date), end=str(end_date), progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol and date range.")

    # yfinance sometimes returns MultiIndex columns for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    data = df[["Close"]].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(time_steps, len(scaled)):
        X.append(scaled[i - time_steps:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    if len(X) < 50:
        raise ValueError(
            f"Only {len(X)} training sequences available — pick a longer date range "
            f"or a smaller lookback window."
        )

    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    tf.random.set_seed(42)
    model = Sequential([
        Input(shape=(time_steps, 1)),
        LSTM(60, return_sequences=True),
        Dropout(0.3),
        LSTM(60, return_sequences=True),
        Dropout(0.3),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")

    history = model.fit(
        X_train, y_train,
        epochs=epochs, batch_size=32, validation_split=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
        verbose=0,
    )

    test_dates = df.index[time_steps + split:]

    return {
        "model": model,
        "scaler": scaler,
        "history": history.history,
        "X_test": X_test,
        "y_test": y_test,
        "test_dates": test_dates,
        "df": df,
        "time_steps": time_steps,
    }


def forecast_future(model, scaler, last_sequence, n_days, time_steps):
    seq = last_sequence.copy()
    preds_scaled = []
    for _ in range(n_days):
        pred = model.predict(seq.reshape(1, time_steps, 1), verbose=0)[0, 0]
        preds_scaled.append(pred)
        seq = np.append(seq[1:], pred)
    return scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1))[:, 0]


# ----------------------------------------------------------------------
# Main panel
# ----------------------------------------------------------------------
if not train_clicked and "last_result" not in st.session_state:
    st.info("👈 Pick a ticker and settings in the sidebar, then click **Train Model & Predict** to begin.")

if train_clicked:
    if start_date >= end_date:
        st.error("Start date must be before end date.")
    else:
        try:
            with st.spinner(f"Downloading {ticker} history and training the LSTM (this can take a minute)..."):
                result = train_lstm(ticker, start_date, end_date, time_steps, epochs)
            st.session_state["last_result"] = result
            st.session_state["last_ticker"] = ticker
            st.session_state["last_forecast_days"] = forecast_days
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong fetching/training on '{ticker}': {e}")

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    ticker_used = st.session_state["last_ticker"]
    model = result["model"]
    scaler = result["scaler"]
    history = result["history"]
    X_test = result["X_test"]
    y_test = result["y_test"]
    test_dates = result["test_dates"]
    df = result["df"]
    ts = result["time_steps"]

    # ---- Evaluate on test set ----
    preds_scaled = model.predict(X_test, verbose=0)
    preds = scaler.inverse_transform(preds_scaled)[:, 0]
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))[:, 0]

    rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
    mae = float(np.mean(np.abs(preds - actual)))
    mape = float(np.mean(np.abs((actual - preds) / actual)) * 100)

    last_close = float(df["Close"].iloc[-1])

    # ---- Forecast future ----
    last_seq = scaler.transform(df[["Close"]].values)[-ts:, 0]
    future_prices = forecast_future(model, scaler, last_seq, st.session_state["last_forecast_days"], ts)
    next_day_price = float(future_prices[0])
    pct_change = (next_day_price - last_close) / last_close * 100
    direction = "📈" if pct_change >= 0 else "📉"

    st.write("")
    st.markdown(
        f"""
        <div class="pred-card">
            <p>{ticker_used} — PREDICTED NEXT CLOSE</p>
            <h2>{direction} ${next_day_price:,.2f}</h2>
            <p>{pct_change:+.2f}% vs last close (${last_close:,.2f})</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-box"><h3>${rmse:,.2f}</h3><p>Test RMSE</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-box"><h3>${mae:,.2f}</h3><p>Test MAE</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-box"><h3>{mape:.2f}%</h3><p>Test MAPE</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-box"><h3>{len(df):,}</h3><p>Trading Days Used</p></div>', unsafe_allow_html=True)

    st.write("")
    tab1, tab2, tab3 = st.tabs(["📊 Actual vs Predicted", "🔮 Future Forecast", "📉 Training Loss"])

    with tab1:
        chart_df = pd.DataFrame({"Actual": actual, "Predicted": preds}, index=test_dates)
        st.line_chart(chart_df)

    with tab2:
        future_dates = pd.bdate_range(
            start=df.index[-1] + pd.Timedelta(days=1),
            periods=st.session_state["last_forecast_days"],
        )
        forecast_df = pd.DataFrame({"Forecasted Close": future_prices}, index=future_dates)
        st.line_chart(forecast_df)
        st.dataframe(
            forecast_df.reset_index().rename(columns={"index": "Date"}).assign(
                **{"Forecasted Close": lambda d: d["Forecasted Close"].round(2)}
            ),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Each future day is forecast recursively — the model's own prediction feeds "
            "back in as input for the next day, so uncertainty compounds the further out you look."
        )

    with tab3:
        loss_df = pd.DataFrame({
            "Train Loss": history["loss"],
            "Validation Loss": history["val_loss"],
        })
        st.line_chart(loss_df)

    with st.expander("ℹ️ About this model"):
        st.markdown(
            f"""
            **Architecture:** `LSTM(60, return_sequences=True)` → `Dropout(0.3)` →
            `LSTM(60, return_sequences=True)` → `Dropout(0.3)` → `LSTM(50)` → `Dropout(0.2)` →
            `Dense(1)`

            **Input:** last {ts} days of closing price (normalized 0–1 with `MinMaxScaler`)
            predicting the next day's closing price.

            **Data:** {ticker_used} daily closing prices from {start_date} to {end_date},
            fetched live via `yfinance` — {len(df):,} trading days, 80/20 chronological train/test split.

            **Note:** models are cached per (ticker, dates, lookback, epochs) combination for
            this session — changing the ticker or settings and clicking the button again will
            train a fresh model.
            """
        )
