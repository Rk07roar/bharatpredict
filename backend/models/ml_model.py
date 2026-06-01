"""
models/ml_model.py
Random Forest + XGBoost ensemble for stock price prediction.
Feature-engineers 50+ technical indicators from OHLCV data.
"""

import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_percentage_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from utils.horizon import horizon_to_days
from utils.technical import TechnicalAnalysis


class MLPredictor:

    def __init__(self):
        self.rf_model   = None
        self.xgb_model  = None
        self.scaler     = None
        self.feature_importances = {}

    # ── Feature engineering ───────────────────────────────────────────────────

    def _build_features(self, data: list) -> tuple:
        """
        Build a rich feature matrix from OHLCV + technical indicators.
        Returns (X, feature_names).
        """
        closes  = np.array([d["close"]  for d in data], dtype=np.float64)
        highs   = np.array([d["high"]   for d in data], dtype=np.float64)
        lows    = np.array([d["low"]    for d in data], dtype=np.float64)
        opens   = np.array([d["open"]   for d in data], dtype=np.float64)
        volumes = np.array([d["volume"] for d in data], dtype=np.float64)

        n = len(closes)
        feats = {}

        # --- Price lags ---
        for lag in [1, 2, 3, 5, 10, 21]:
            feats[f"lag_{lag}"] = np.concatenate([np.full(lag, np.nan), closes[:-lag]])

        # --- Returns ---
        for w in [1, 5, 10, 21]:
            shifted = np.concatenate([np.full(w, np.nan), closes[:-w]])
            feats[f"ret_{w}d"] = (closes - shifted) / (shifted + 1e-8)

        # --- Moving averages ---
        for w in [5, 10, 20, 50, 200]:
            ma = _rolling_mean(closes, w)
            feats[f"ma_{w}"]      = ma
            feats[f"price_ma_{w}"] = closes / (ma + 1e-8) - 1

        # --- Volatility ---
        for w in [5, 10, 20]:
            feats[f"vol_{w}d"] = _rolling_std(closes, w)

        # --- RSI ---
        feats["rsi_14"] = _rsi(closes, 14)

        # --- MACD ---
        ema12 = _ema(closes, 12)
        ema26 = _ema(closes, 26)
        macd  = ema12 - ema26
        feats["macd"]        = macd
        feats["macd_signal"] = _ema(macd, 9)
        feats["macd_hist"]   = macd - _ema(macd, 9)

        # --- Bollinger Bands ---
        ma20   = _rolling_mean(closes, 20)
        std20  = _rolling_std(closes, 20)
        feats["bb_upper"]   = ma20 + 2 * std20
        feats["bb_lower"]   = ma20 - 2 * std20
        feats["bb_width"]   = (4 * std20) / (ma20 + 1e-8)
        feats["bb_pct"]     = (closes - (ma20 - 2 * std20)) / (4 * std20 + 1e-8)

        # --- Volume features ---
        vol_ma20 = _rolling_mean(volumes, 20)
        feats["volume_ratio"] = volumes / (vol_ma20 + 1e-8)
        feats["obv"]          = _obv(closes, volumes)

        # --- Candlestick features ---
        feats["hl_range"]  = (highs - lows) / (closes + 1e-8)
        feats["oc_range"]  = (closes - opens) / (opens + 1e-8)
        feats["upper_wick"] = (highs - np.maximum(opens, closes)) / (closes + 1e-8)
        feats["lower_wick"] = (np.minimum(opens, closes) - lows)  / (closes + 1e-8)

        # --- ATR ---
        feats["atr_14"] = _atr(highs, lows, closes, 14)

        # --- Stochastic ---
        feats["stoch_k"], feats["stoch_d"] = _stochastic(highs, lows, closes)

        # --- CCI ---
        feats["cci_20"] = _cci(highs, lows, closes, 20)

        # Assemble into matrix, drop NaN rows
        feat_names = list(feats.keys())
        X_raw = np.column_stack([feats[f] for f in feat_names])
        return X_raw, feat_names

    # ── Model training ────────────────────────────────────────────────────────

    def _train(self, X: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler()
        X_sc = self.scaler.fit_transform(X)

        self.rf_model = RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=5, n_jobs=-1, random_state=42
        )
        self.rf_model.fit(X_sc, y)

        if XGB_AVAILABLE:
            self.xgb_model = xgb.XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                objective="reg:squarederror", random_state=42, n_jobs=-1
            )
            self.xgb_model.fit(X_sc, y, verbose=False)

    def _predict_single(self, x: np.ndarray) -> float:
        x_sc = self.scaler.transform(x.reshape(1, -1))
        rf_pred = float(self.rf_model.predict(x_sc)[0])
        if self.xgb_model is not None:
            xgb_pred = float(self.xgb_model.predict(x_sc)[0])
            return rf_pred * 0.45 + xgb_pred * 0.55
        return rf_pred

    # ── Recursive multi-step forecast ─────────────────────────────────────────

    def predict(self, data: list, horizon: str = "1w") -> dict:
        n_days = horizon_to_days(horizon)
        closes = [d["close"] for d in data]
        dates  = [d["date"]  for d in data]

        if not SKLEARN_AVAILABLE or len(data) < 250:
            return self._fallback(closes, dates[-1], n_days)

        try:
            X_raw, feat_names = self._build_features(data)

            # Remove rows with NaN
            valid_mask = ~np.any(np.isnan(X_raw), axis=1)
            X_clean    = X_raw[valid_mask]
            closes_arr = np.array(closes)[valid_mask]

            # Shift target by 1 (predict next-day close)
            X_train = X_clean[:-1]
            y_train = closes_arr[1:]

            self._train(X_train, y_train)

            # Feature importance
            if hasattr(self.rf_model, "feature_importances_"):
                imp = self.rf_model.feature_importances_
                top5_idx = np.argsort(imp)[-5:][::-1]
                self.feature_importances = {feat_names[i]: round(float(imp[i]), 4) for i in top5_idx}

            # Recursive forecasting: reuse last known feature row, updating lags
            preds = []
            current_data = list(data)   # rolling copy

            for step in range(n_days):
                X_step, _ = self._build_features(current_data)
                valid_rows = X_step[~np.any(np.isnan(X_step), axis=1)]
                if len(valid_rows) == 0:
                    break
                last_row = valid_rows[-1]
                pred     = self._predict_single(last_row)
                preds.append(round(max(pred, 0.01), 2))

                # Append synthetic data point for next iteration
                current_data.append({
                    "close": pred, "open": pred, "high": pred * 1.005,
                    "low": pred * 0.995, "volume": current_data[-1]["volume"],
                    "date": _next_business_day(current_data[-1]["date"])
                })

            if not preds:
                return self._fallback(closes, dates[-1], n_days)

            return self._format(preds, closes[-1], dates[-1], n_days)

        except Exception as e:
            return self._fallback(closes, dates[-1], n_days, note=str(e))

    def _fallback(self, closes: list, last_date: str, n_days: int, note: str = "") -> dict:
        arr = np.array(closes[-60:], dtype=np.float64)
        trend = (arr[-1] - arr[-20]) / 20 if len(arr) >= 20 else 0
        preds = [round(float(arr[-1] + trend * (i + 1) * 0.5), 2) for i in range(n_days)]
        return self._format(preds, closes[-1], last_date, n_days, variant=f"linear_fallback {note}")

    def _format(self, preds: list, current: float, last_date: str,
                n_days: int, variant: str = "RF+XGBoost") -> dict:
        target     = preds[-1]
        change_pct = (target - current) / current * 100
        signal     = "BUY" if change_pct > 2 else ("SELL" if change_pct < -2 else "HOLD")
        sigma      = np.std(preds) if len(preds) > 1 else abs(target - current) * 0.1

        forecast_dates = _bdays(last_date, n_days)
        forecast = [{"date": d, "price": p} for d, p in zip(forecast_dates, preds)]

        return {
            "model":              "ML",
            "model_variant":      variant,
            "forecast":           forecast,
            "target_price":       round(target, 2),
            "current_price":      round(current, 2),
            "change_pct":         round(change_pct, 2),
            "signal":             signal,
            "confidence_lo":      round(target - 1.96 * sigma, 2),
            "confidence_hi":      round(target + 1.96 * sigma, 2),
            "confidence_pct":     95,
            "feature_importance": self.feature_importances,
        }


# ── Technical helper functions ────────────────────────────────────────────────

def _rolling_mean(arr, w):
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(w - 1, len(arr)):
        out[i] = arr[i - w + 1 : i + 1].mean()
    return out

def _rolling_std(arr, w):
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(w - 1, len(arr)):
        out[i] = arr[i - w + 1 : i + 1].std()
    return out

def _ema(arr, span):
    out = np.full_like(arr, np.nan, dtype=np.float64)
    k   = 2 / (span + 1)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        if np.isnan(out[i - 1]) if i > 0 else True:
            out[i] = arr[i]
        else:
            out[i] = arr[i] * k + out[i - 1] * (1 - k)
    return out

def _rsi(closes, period=14):
    delta = np.diff(closes, prepend=closes[0])
    gain  = np.where(delta > 0, delta, 0)
    loss  = np.where(delta < 0, -delta, 0)
    avg_g = _rolling_mean(gain, period)
    avg_l = _rolling_mean(loss, period)
    rs    = avg_g / (avg_l + 1e-8)
    return 100 - 100 / (1 + rs)

def _obv(closes, volumes):
    obv = np.zeros(len(closes))
    for i in range(1, len(closes)):
        if closes[i] > closes[i - 1]:
            obv[i] = obv[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            obv[i] = obv[i - 1] - volumes[i]
        else:
            obv[i] = obv[i - 1]
    return obv / (np.abs(obv).max() + 1e-8)

def _atr(highs, lows, closes, period=14):
    tr  = np.maximum(highs - lows, np.maximum(
          np.abs(highs - np.roll(closes, 1)),
          np.abs(lows  - np.roll(closes, 1))))
    return _rolling_mean(tr, period)

def _stochastic(highs, lows, closes, k=14, d=3):
    hh = np.array([highs[max(0, i - k + 1):i + 1].max() for i in range(len(closes))], dtype=np.float64)
    ll = np.array([lows[max(0, i - k + 1):i + 1].min()  for i in range(len(closes))], dtype=np.float64)
    stoch_k = (closes - ll) / (hh - ll + 1e-8) * 100
    stoch_d = _rolling_mean(stoch_k, d)
    return stoch_k, stoch_d

def _cci(highs, lows, closes, period=20):
    tp   = (highs + lows + closes) / 3
    tp_ma = _rolling_mean(tp, period)
    md    = np.array([np.mean(np.abs(tp[max(0, i - period + 1):i + 1] - tp_ma[i]))
                      for i in range(len(tp))], dtype=np.float64)
    return (tp - tp_ma) / (0.015 * md + 1e-8)

def _next_business_day(date_str: str) -> str:
    d = datetime.strptime(date_str[:10], "%Y-%m-%d") + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")

def _bdays(start_str: str, n: int) -> list:
    start = datetime.strptime(start_str[:10], "%Y-%m-%d")
    dates, cur = [], start + timedelta(days=1)
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return dates
