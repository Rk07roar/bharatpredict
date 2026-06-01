"""
models/arima_model.py
ARIMA / SARIMA statistical time-series predictor.
Auto-selects best (p,d,q) order using AIC minimisation.
"""

import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller, acf, pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

from utils.horizon import horizon_to_days


class ARIMAPredictor:

    def __init__(self):
        self.model_fit = None

    # ── Stationarity & order selection ───────────────────────────────────────

    def _differencing_order(self, series: np.ndarray) -> int:
        """Return d=0,1,2 based on ADF test p-value."""
        for d in range(3):
            if d == 0:
                s = series
            elif d == 1:
                s = np.diff(series)
            else:
                s = np.diff(series, n=2)
            _, pval, *_ = adfuller(s, autolag="AIC")
            if pval < 0.05:
                return d
        return 1

    def _best_order(self, series: np.ndarray, max_p: int = 5, max_q: int = 5) -> tuple:
        """Grid search (p, d, q) by AIC on training set."""
        d = self._differencing_order(series)
        best_aic, best_order = np.inf, (1, d, 1)
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    m = SARIMAX(series, order=(p, d, q),
                                enforce_stationarity=False,
                                enforce_invertibility=False).fit(disp=False)
                    if m.aic < best_aic:
                        best_aic, best_order = m.aic, (p, d, q)
                except Exception:
                    pass
        return best_order

    # ── Prediction ────────────────────────────────────────────────────────────

    def _fallback(self, closes: list, n_days: int) -> list:
        """Exponential weighted moving average fallback."""
        arr = np.array(closes[-120:], dtype=np.float64)
        alpha = 0.15
        ewm = arr[-1]
        preds = []
        for i in range(n_days):
            ewm = alpha * arr[-1] + (1 - alpha) * ewm
            trend = (arr[-1] - arr[-20]) / 20 if len(arr) >= 20 else 0
            preds.append(round(float(ewm + trend * (i + 1) * 0.3), 2))
        return preds

    def predict(self, data: list, horizon: str = "1w") -> dict:
        n_days = horizon_to_days(horizon)
        closes = np.array([d["close"] for d in data], dtype=np.float64)
        dates  = [d["date"] for d in data]

        if not STATSMODELS_AVAILABLE or len(closes) < 60:
            preds = self._fallback(closes.tolist(), n_days)
            return self._format(preds, closes[-1], dates[-1], n_days, "ewma_fallback")

        try:
            # Use last 500 data points for speed
            series = closes[-500:]
            order  = self._best_order(series, max_p=3, max_q=3)

            model    = SARIMAX(series, order=order,
                               enforce_stationarity=False,
                               enforce_invertibility=False)
            self.model_fit = model.fit(disp=False, maxiter=200)

            forecast_obj = self.model_fit.get_forecast(steps=n_days)
            mean_forecast = forecast_obj.predicted_mean
            ci            = forecast_obj.conf_int(alpha=0.05)

            preds = [round(max(float(p), 0.01), 2) for p in mean_forecast]
            ci_lo = round(max(float(ci.iloc[-1, 0]), 0.01), 2)
            ci_hi = round(float(ci.iloc[-1, 1]), 2)

            return self._format(preds, closes[-1], dates[-1], n_days,
                                f"ARIMA{order}", ci_lo=ci_lo, ci_hi=ci_hi)

        except Exception as e:
            preds = self._fallback(closes.tolist(), n_days)
            return self._format(preds, closes[-1], dates[-1], n_days, f"ewma ({e})")

    # ── Formatting ────────────────────────────────────────────────────────────

    def _format(self, preds: list, current: float, last_date: str,
                n_days: int, model_name: str, ci_lo: float = None, ci_hi: float = None) -> dict:
        target     = preds[-1]
        change_pct = (target - current) / current * 100
        signal     = "BUY" if change_pct > 2 else ("SELL" if change_pct < -2 else "HOLD")

        if ci_lo is None:
            sigma = np.std(preds) if len(preds) > 1 else abs(target - current) * 0.1
            ci_lo = round(target - 1.96 * sigma, 2)
            ci_hi = round(target + 1.96 * sigma, 2)

        forecast_dates = _business_days(last_date, n_days)
        forecast = [{"date": d, "price": p} for d, p in zip(forecast_dates, preds)]

        return {
            "model":          "ARIMA",
            "model_variant":  model_name,
            "forecast":       forecast,
            "target_price":   round(target, 2),
            "current_price":  round(current, 2),
            "change_pct":     round(change_pct, 2),
            "signal":         signal,
            "confidence_lo":  ci_lo,
            "confidence_hi":  ci_hi,
            "confidence_pct": 95,
        }


def _business_days(start_str: str, n: int) -> list:
    start = datetime.strptime(start_str[:10], "%Y-%m-%d")
    dates, cur = [], start + timedelta(days=1)
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return dates
