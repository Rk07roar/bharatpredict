"""
models/ensemble.py
Weighted ensemble that combines LSTM, ARIMA, ML, and Sentiment predictions.
Weights are dynamically adjusted based on horizon length.
"""

import numpy as np
from datetime import datetime, timedelta
from utils.horizon import horizon_to_days


# Default weights per horizon (short → long term)
# Format: {horizon_label: {model: weight}}
HORIZON_WEIGHTS = {
    "1d":  {"lstm": 0.40, "arima": 0.30, "ml": 0.20, "sentiment": 0.10},
    "1w":  {"lstm": 0.35, "arima": 0.25, "ml": 0.30, "sentiment": 0.10},
    "1m":  {"lstm": 0.30, "arima": 0.20, "ml": 0.40, "sentiment": 0.10},
    "3m":  {"lstm": 0.25, "arima": 0.15, "ml": 0.50, "sentiment": 0.10},
    "6m":  {"lstm": 0.20, "arima": 0.10, "ml": 0.60, "sentiment": 0.10},
    "1y":  {"lstm": 0.15, "arima": 0.05, "ml": 0.70, "sentiment": 0.10},
}

MODEL_KEY_MAP = {
    "lstm":      "lstm",
    "arima":     "arima",
    "ml":        "ml",
    "sentiment": "sentiment",
}


class EnsemblePredictor:

    def combine(self, model_results: dict, horizon: str = "1w") -> dict:
        """
        Combine individual model predictions into a weighted ensemble.

        model_results keys: "lstm", "arima", "ml", "sentiment"
        Each value has: target_price, change_pct, signal, forecast, confidence_lo/hi
        """
        weights = HORIZON_WEIGHTS.get(horizon, HORIZON_WEIGHTS["1w"])
        available = {k: v for k, v in model_results.items() if v and "target_price" in v}

        if not available:
            return {"error": "No models produced predictions"}

        # Renormalise weights for available models only
        total_w = sum(weights.get(k, 0.25) for k in available)
        norm_w  = {k: weights.get(k, 0.25) / total_w for k in available}

        # Weighted target price
        target_price = sum(
            available[k]["target_price"] * norm_w[k] for k in available
        )

        # Current price (average across models for safety)
        current_prices = [available[k].get("current_price", target_price) for k in available]
        current_price  = np.mean(current_prices)

        change_pct = (target_price - current_price) / current_price * 100

        # Confidence interval: weighted average of each model's CI
        ci_lo_vals = [available[k].get("confidence_lo", target_price * 0.95) for k in available]
        ci_hi_vals = [available[k].get("confidence_hi", target_price * 1.05) for k in available]
        ci_lo = sum(ci_lo_vals[i] * norm_w[k] for i, k in enumerate(available))
        ci_hi = sum(ci_hi_vals[i] * norm_w[k] for i, k in enumerate(available))

        # Signal voting (weighted)
        signal_weights = {"BUY": 0, "SELL": 0, "HOLD": 0}
        for k in available:
            sig = available[k].get("signal", "HOLD")
            signal_weights[sig] = signal_weights.get(sig, 0) + norm_w[k]
        ensemble_signal = max(signal_weights, key=signal_weights.get)

        # Combine forecasts (weighted average per date slot)
        combined_forecast = self._merge_forecasts(available, norm_w, horizon)

        # Agreement score: how aligned are the models?
        signals = [available[k].get("signal", "HOLD") for k in available]
        dominant = max(set(signals), key=signals.count)
        agreement_pct = round(signals.count(dominant) / len(signals) * 100, 0)

        # Conviction level
        conviction = (
            "High"   if agreement_pct >= 75 and abs(change_pct) > 3 else
            "Medium" if agreement_pct >= 50 else
            "Low"
        )

        # Risk assessment
        price_range  = ci_hi - ci_lo
        risk_ratio   = price_range / current_price if current_price > 0 else 0
        risk_level   = "High" if risk_ratio > 0.15 else ("Medium" if risk_ratio > 0.07 else "Low")

        n_days = horizon_to_days(horizon)

        return {
            "horizon":         horizon,
            "n_days":          n_days,
            "current_price":   round(current_price, 2),
            "target_price":    round(target_price, 2),
            "change_pct":      round(change_pct, 2),
            "signal":          ensemble_signal,
            "conviction":      conviction,
            "agreement_pct":   int(agreement_pct),
            "risk_level":      risk_level,
            "confidence_lo":   round(ci_lo, 2),
            "confidence_hi":   round(ci_hi, 2),
            "confidence_pct":  95,
            "weights_used":    {k: round(norm_w[k], 3) for k in norm_w},
            "model_signals":   {k: available[k].get("signal", "HOLD") for k in available},
            "model_targets":   {k: round(available[k]["target_price"], 2) for k in available},
            "forecast":        combined_forecast,
            "generated_at":    datetime.now().isoformat(),
        }

    def _merge_forecasts(self, available: dict, norm_w: dict, horizon: str) -> list:
        """
        Merge per-model forecasts into a single weighted forecast series.
        Aligns by index position (not date, as models may skip weekends differently).
        """
        all_forecasts = {}
        for model_key, result in available.items():
            fc = result.get("forecast", [])
            for i, point in enumerate(fc):
                if i not in all_forecasts:
                    all_forecasts[i] = {"date": point["date"], "prices": [], "weights": []}
                all_forecasts[i]["prices"].append(point["price"])
                all_forecasts[i]["weights"].append(norm_w.get(model_key, 0.25))

        merged = []
        for i in sorted(all_forecasts.keys()):
            slot = all_forecasts[i]
            prices  = np.array(slot["prices"])
            weights = np.array(slot["weights"])
            weights = weights / weights.sum()
            avg_price = float(np.dot(prices, weights))
            merged.append({"date": slot["date"], "price": round(avg_price, 2)})

        return merged
