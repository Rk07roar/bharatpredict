"""
models/lstm_model.py
LSTM (Long Short-Term Memory) deep learning predictor.
Uses TensorFlow/Keras for sequence modelling on price data.
"""

import numpy as np
from datetime import datetime, timedelta

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from sklearn.preprocessing import MinMaxScaler
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from utils.horizon import horizon_to_days


class LSTMPredictor:
    """
    Bidirectional LSTM with dropout for stock price prediction.
    Falls back to a lightweight statistical approximation if TensorFlow
    is not installed (useful in restricted environments).
    """

    def __init__(self, lookback: int = 60, units: int = 128, epochs: int = 50):
        self.lookback = lookback
        self.units    = units
        self.epochs   = epochs
        self.scaler   = None
        self.model    = None

    # ── Data preparation ──────────────────────────────────────────────────────

    def _build_features(self, data: list) -> np.ndarray:
        """Create multi-feature matrix: close, volume_norm, hl_ratio, oc_ratio."""
        closes  = np.array([d["close"]  for d in data], dtype=np.float32)
        highs   = np.array([d["high"]   for d in data], dtype=np.float32)
        lows    = np.array([d["low"]    for d in data], dtype=np.float32)
        opens   = np.array([d["open"]   for d in data], dtype=np.float32)
        volumes = np.array([d["volume"] for d in data], dtype=np.float32)

        hl_ratio = (highs - lows)   / (closes + 1e-8)
        oc_ratio = (closes - opens) / (opens  + 1e-8)
        vol_norm = volumes / (volumes.max() + 1e-8)

        return np.column_stack([closes, hl_ratio, oc_ratio, vol_norm])

    def _make_sequences(self, features: np.ndarray):
        X, y = [], []
        for i in range(self.lookback, len(features)):
            X.append(features[i - self.lookback : i])
            y.append(features[i, 0])           # predict scaled close
        return np.array(X), np.array(y)

    def _build_model(self, n_features: int):
        model = Sequential([
            Bidirectional(LSTM(self.units, return_sequences=True),
                          input_shape=(self.lookback, n_features)),
            Dropout(0.2),
            LSTM(self.units // 2, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer=Adam(1e-3), loss="huber")
        return model

    # ── Prediction ────────────────────────────────────────────────────────────

    def _statistical_fallback(self, closes: list, n_days: int) -> list:
        """Simple weighted linear trend + noise when TF unavailable."""
        arr = np.array(closes[-90:], dtype=np.float64)
        weights = np.linspace(0.5, 1.0, len(arr))
        trend = np.polyfit(np.arange(len(arr)), arr, 1, w=weights)
        slope, intercept = trend

        preds = []
        last_price = arr[-1]
        for i in range(1, n_days + 1):
            drift  = slope * i * 0.7          # dampen long-term trend
            noise  = np.random.normal(0, arr.std() * 0.01)
            p      = max(last_price + drift + noise, last_price * 0.5)
            preds.append(round(float(p), 2))
        return preds

    def predict(self, data: list, horizon: str = "1w") -> dict:
        n_days  = horizon_to_days(horizon)
        closes  = [d["close"] for d in data]
        dates   = [d["date"]  for d in data]

        if not TF_AVAILABLE or len(data) < self.lookback + 30:
            # Fallback mode
            preds = self._statistical_fallback(closes, n_days)
            return self._format_result(preds, closes[-1], dates[-1], n_days, "fallback")

        try:
            features = self._build_features(data)
            n_feat   = features.shape[1]

            # Scale only the close column for prediction target
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            features_scaled = self.scaler.fit_transform(features)

            X, y = self._make_sequences(features_scaled)
            split = int(len(X) * 0.9)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            self.model = self._build_model(n_feat)
            callbacks  = [
                EarlyStopping(patience=8, restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(factor=0.5, patience=4, verbose=0),
            ]
            self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=self.epochs,
                batch_size=32,
                callbacks=callbacks,
                verbose=0,
            )

            # Multi-step rolling forecast
            last_seq = features_scaled[-self.lookback:].copy()
            preds_scaled = []
            for _ in range(n_days):
                inp = last_seq[np.newaxis, :, :]
                pred_s = float(self.model.predict(inp, verbose=0)[0, 0])
                preds_scaled.append(pred_s)
                # roll window: append new row keeping all features
                new_row        = last_seq[-1].copy()
                new_row[0]     = pred_s
                last_seq       = np.vstack([last_seq[1:], new_row])

            # Inverse-transform close column
            dummy = np.zeros((len(preds_scaled), n_feat))
            dummy[:, 0] = preds_scaled
            preds_real = self.scaler.inverse_transform(dummy)[:, 0]
            preds      = [round(float(p), 2) for p in preds_real]

            return self._format_result(preds, closes[-1], dates[-1], n_days, "bidirectional_lstm")

        except Exception as e:
            preds = self._statistical_fallback(closes, n_days)
            return self._format_result(preds, closes[-1], dates[-1], n_days, f"fallback ({e})")

    # ── Output formatting ─────────────────────────────────────────────────────

    def _format_result(self, preds: list, current: float, last_date: str,
                       n_days: int, model_name: str) -> dict:
        target      = preds[-1]
        change_pct  = ((target - current) / current) * 100
        signal      = "BUY" if change_pct > 2 else ("SELL" if change_pct < -2 else "HOLD")

        # Build dated forecast
        forecast_dates = _business_days_from(last_date, n_days)
        forecast = [{"date": d, "price": p} for d, p in zip(forecast_dates, preds)]

        # Confidence interval (±1σ of price changes)
        diffs = np.diff(preds)
        sigma = float(np.std(diffs)) if len(diffs) > 1 else abs(target - current) * 0.1
        ci_lo = round(target - 1.96 * sigma * np.sqrt(n_days) * 0.5, 2)
        ci_hi = round(target + 1.96 * sigma * np.sqrt(n_days) * 0.5, 2)

        return {
            "model":           "LSTM",
            "model_variant":   model_name,
            "forecast":        forecast,
            "target_price":    round(target, 2),
            "current_price":   round(current, 2),
            "change_pct":      round(change_pct, 2),
            "signal":          signal,
            "confidence_lo":   ci_lo,
            "confidence_hi":   ci_hi,
            "confidence_pct":  95,
        }


def _business_days_from(start_date_str: str, n: int) -> list:
    """Return n weekday dates after start_date_str."""
    start = datetime.strptime(start_date_str[:10], "%Y-%m-%d")
    dates, cur = [], start + timedelta(days=1)
    while len(dates) < n:
        if cur.weekday() < 5:           # Mon–Fri
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return dates
