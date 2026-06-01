# 🇮🇳 BharatPredict — AI Indian Stock Market Prediction Engine

> Predict NSE & BSE stocks using LSTM, ARIMA, Random Forest/XGBoost and News Sentiment — from next day to next year.

---

## 🏗️ Architecture

```
bharatpredict/
├── backend/                  # Python Flask API
│   ├── app.py                # Main API server (Flask)
│   ├── requirements.txt      # Python dependencies
│   ├── data/
│   │   └── fetcher.py        # NSE/BSE data via yfinance
│   ├── models/
│   │   ├── lstm_model.py     # Bidirectional LSTM (TensorFlow)
│   │   ├── arima_model.py    # ARIMA/SARIMA (statsmodels)
│   │   ├── ml_model.py       # Random Forest + XGBoost
│   │   ├── sentiment.py      # News sentiment (VADER + RSS)
│   │   └── ensemble.py       # Weighted ensemble combiner
│   └── utils/
│       ├── technical.py      # 20+ technical indicators
│       └── horizon.py        # Horizon utilities
│
├── frontend/                 # React + Recharts dashboard
│   └── src/
│       └── App.jsx           # Full dashboard UI
│
└── start.sh                  # One-command startup
```

---

## 🚀 Quick Start

### Option 1 — One command
```bash
chmod +x start.sh && ./start.sh
```

### Option 2 — Manual

**Backend:**
```bash
cd backend
pip install -r requirements.txt
python app.py
# API running at http://localhost:5000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
# Dashboard at http://localhost:5173
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Health check |
| `/api/search?q=TCS&exchange=NSE` | GET | Search stocks |
| `/api/quote/{symbol}` | GET | Live quote |
| `/api/historical/{symbol}` | GET | OHLCV history |
| `/api/predict/{symbol}` | GET | Full AI prediction |
| `/api/technicals/{symbol}` | GET | Technical indicators |
| `/api/sentiment/{symbol}` | GET | News sentiment |
| `/api/compare?symbols=TCS,INFY` | GET | Compare stocks |

### Predict parameters
```
GET /api/predict/RELIANCE?exchange=NSE&horizon=1m&models=lstm,arima,ml,sentiment
```
- `exchange`: `NSE` or `BSE`
- `horizon`: `1d` | `1w` | `1m` | `3m` | `6m` | `1y`
- `models`: comma-separated list (default: all)

### Example Response
```json
{
  "symbol": "RELIANCE",
  "current_price": 2850.45,
  "ensemble": {
    "target_price": 3050.20,
    "change_pct": 7.01,
    "signal": "BUY",
    "conviction": "High",
    "agreement_pct": 75,
    "risk_level": "Medium",
    "confidence_lo": 2820.00,
    "confidence_hi": 3280.00,
    "forecast": [{"date": "2025-01-02", "price": 2870.50}, ...]
  },
  "predictions": {
    "lstm":  { "target_price": 3020.10, "signal": "BUY", ... },
    "arima": { "target_price": 2950.80, "signal": "BUY", ... },
    "ml":    { "target_price": 3100.00, "signal": "BUY", ... },
    "sentiment": { "overall": "BULLISH", "sentiment_score": 68, ... }
  },
  "technicals": { ... }
}
```

---

## 🧠 AI Models

### 1. LSTM Deep Learning
- **Architecture**: Bidirectional LSTM × 2 + Dropout
- **Features**: OHLCV + HL ratio + OC ratio + volume normalisation
- **Training**: EarlyStopping + ReduceLROnPlateau
- **Best for**: Short-term (1d–1w) pattern recognition

### 2. ARIMA / SARIMA
- **Auto order selection**: Grid search over (p,d,q) by AIC
- **Stationarity test**: ADF test for differencing order d
- **Output**: Forecast + 95% confidence intervals
- **Best for**: Trending / seasonal markets

### 3. Random Forest + XGBoost Ensemble
- **50+ features**: MA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, CCI, Williams %R, OBV, VWAP, candlestick patterns
- **Recursive forecasting**: Iteratively appends synthetic data
- **Best for**: Long-term (3m–1y) with rich feature signals

### 4. News Sentiment (VADER + RSS)
- **Sources**: Economic Times, Moneycontrol, Livemint, NDTV Profit
- **Engine**: VADER NLP + domain-specific Indian financial keywords
- **Output**: Fear & Greed index (0–100), article-level scoring
- **Best for**: Event-driven price moves

### 5. Weighted Ensemble
Dynamic weights by horizon:

| Horizon | LSTM | ARIMA | ML | Sentiment |
|---------|------|-------|----|-----------|
| 1 Day   | 40%  | 30%   | 20%| 10%       |
| 1 Week  | 35%  | 25%   | 30%| 10%       |
| 1 Month | 30%  | 20%   | 40%| 10%       |
| 3 Month | 25%  | 15%   | 50%| 10%       |
| 6 Month | 20%  | 10%   | 60%| 10%       |
| 1 Year  | 15%  | 5%    | 70%| 10%       |

---

## 📊 Technical Indicators Computed

**Moving Averages**: SMA 5/10/20/50/100/200, EMA 9/21/50  
**Momentum**: RSI, MACD, Stochastic %K/%D, CCI, Williams %R  
**Volatility**: ATR, Bollinger Bands (width, %B), Historical Vol  
**Volume**: OBV, VWAP, Volume Ratio  
**Trend**: ADX, Ichimoku (Tenkan/Kijun), Price Momentum 1m/3m/6m/1y  
**S&R**: Pivot points, R1/R2, S1/S2, 52-week high/low  

---

## 🎯 Covered Stocks

- **NSE**: 45+ stocks including all Nifty 50 heavyweights
- **BSE**: 30+ stocks with BSE codes
- **Indices**: Nifty 50 (^NSEI), Bank Nifty (^NSEBANK)

---

## ⚙️ Requirements

| Component | Version |
|-----------|---------|
| Python    | 3.10+   |
| Node.js   | 18+     |
| TensorFlow| 2.16+   |
| RAM       | 4GB min, 8GB recommended |

---

## ⚠️ Disclaimer

> BharatPredict is for **educational and research purposes only**. Stock market predictions are inherently uncertain. Do not make investment decisions based solely on these predictions. Always consult a SEBI-registered financial advisor before investing.

---

## 🔮 Roadmap

- [ ] Options chain analysis (F&O)
- [ ] Sector rotation signals
- [ ] Portfolio optimisation (Markowitz)
- [ ] SMS/Email alerts for signals
- [ ] Backtesting engine with Sharpe ratio
- [ ] Paper trading mode
- [ ] Hindi language UI
- [ ] Mobile app (React Native)
