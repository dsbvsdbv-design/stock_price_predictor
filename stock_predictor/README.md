# Stock Price Predictor (Deep Learning LSTM + Streamlit)

Predicts a stock's next closing price (and forecasts several days ahead) using a 3-layer
LSTM neural network, trained live on real historical data pulled from Yahoo Finance.

## 📁 Project structure
```
stock_predictor/
├── app/
│   └── app.py              # Streamlit frontend (trains on-demand per ticker)
├── requirements.txt
├── packages.txt
├── Run_App.bat              # double-click to launch on Windows
└── README.md
```

## ⚙️ Setup
```bash
pip install -r requirements.txt
```

## 🚀 Run
```bash
cd app
streamlit run app.py
```
Or on Windows, just double-click `Run_App.bat`.

## How it works
1. Pick a stock ticker in the sidebar (a preset list, or type any Yahoo Finance symbol —
   e.g. `AAPL`, `TSLA`, `RELIANCE.NS`, `TCS.NS`)
2. Pick a date range and model settings (lookback window, epochs, forecast horizon)
3. Click **Train Model & Predict** — this downloads that stock's real price history via
   `yfinance`, trains a fresh LSTM on it (cached per settings so it won't retrain
   unnecessarily), and shows:
   - Predicted next closing price + % change
   - RMSE / MAE / MAPE on a held-out test period
   - Actual vs predicted chart on the test set
   - A recursive multi-day future forecast
   - Training loss curves

## Model details (for your viva)
- **Architecture:** `LSTM(60, return_sequences=True)` → `Dropout(0.3)` →
  `LSTM(60, return_sequences=True)` → `Dropout(0.3)` → `LSTM(50)` → `Dropout(0.2)` → `Dense(1)`
- **Input:** the last N days of closing price (`MinMaxScaler`-normalized to 0–1), predicting
  the next day's closing price — a classic sliding-window time-series setup
- **Loss / optimizer:** mean squared error, Adam, with `EarlyStopping` on validation loss
- **Train/test split:** chronological 80/20 (never shuffled — time series must preserve order)
- **Future forecasting:** recursive — each predicted day is fed back in as input for the next
  day's prediction, so uncertainty compounds the further out you forecast

## ⚠️ Important note
This is an educational deep-learning demo, **not investment advice**. Stock prices are
influenced by countless real-world factors an LSTM trained only on past prices cannot see
(news, earnings, macro events, etc.) — treat predictions as a technical exercise, not a
signal to trade on.
