"""
utils/technical.py
Computes 20+ technical analysis indicators from OHLCV data.
Used by both the API and ML model for feature engineering.
"""

import numpy as np
from typing import List, Dict


class TechnicalAnalysis:

    def __init__(self, data: list):
        """data: list of {date, open, high, low, close, volume} dicts"""
        self.data    = data
        self.closes  = np.array([d["close"]  for d in data], dtype=np.float64)
        self.highs   = np.array([d["high"]   for d in data], dtype=np.float64)
        self.lows    = np.array([d["low"]    for d in data], dtype=np.float64)
        self.opens   = np.array([d["open"]   for d in data], dtype=np.float64)
        self.volumes = np.array([d["volume"] for d in data], dtype=np.float64)

    # ── Public entry point ────────────────────────────────────────────────────

    def get_all(self) -> dict:
        return {
            "moving_averages":   self.moving_averages(),
            "momentum":          self.momentum(),
            "volatility":        self.volatility(),
            "volume":            self.volume_indicators(),
            "trend":             self.trend_indicators(),
            "support_resistance": self.support_resistance(),
            "summary":           self.summary_signal(),
        }

    # ── Moving Averages ───────────────────────────────────────────────────────

    def moving_averages(self) -> dict:
        c = self.closes
        curr = c[-1]

        def sma(w):
            return round(float(c[-w:].mean()), 2) if len(c) >= w else None

        def ema(span):
            k, out = 2 / (span + 1), c[0]
            for v in c[1:]:
                out = v * k + out * (1 - k)
            return round(float(out), 2)

        ma_vals = {
            "sma_5":   sma(5),   "sma_10":  sma(10),  "sma_20":  sma(20),
            "sma_50":  sma(50),  "sma_100": sma(100), "sma_200": sma(200),
            "ema_9":   ema(9),   "ema_21":  ema(21),  "ema_50":  ema(50),
        }

        signals = {}
        for k, v in ma_vals.items():
            if v is not None:
                signals[k] = "BUY" if curr > v else "SELL"

        return {**ma_vals, "current_price": round(curr, 2), "signals": signals}

    # ── Momentum ──────────────────────────────────────────────────────────────

    def momentum(self) -> dict:
        c = self.closes
        rsi_val = self._rsi(14)

        # MACD
        ema12 = self._ema_series(c, 12)
        ema26 = self._ema_series(c, 26)
        macd_line   = ema12 - ema26
        signal_line = self._ema_series(macd_line, 9)
        macd_hist   = macd_line - signal_line

        # Stochastic
        k_period = 14
        hh = np.array([self.highs[max(0, i - k_period + 1):i + 1].max() for i in range(len(c))])
        ll = np.array([self.lows[max(0,  i - k_period + 1):i + 1].min() for i in range(len(c))])
        stoch_k = (c - ll) / (hh - ll + 1e-8) * 100
        stoch_d = self._rolling_mean(stoch_k, 3)

        # CCI
        tp  = (self.highs + self.lows + c) / 3
        tp_ma = self._rolling_mean(tp, 20)
        md  = np.array([np.mean(np.abs(tp[max(0, i - 19):i + 1] - tp_ma[i])) for i in range(len(tp))])
        cci = (tp - tp_ma) / (0.015 * md + 1e-8)

        # Williams %R
        hh14 = np.array([self.highs[max(0, i - 13):i + 1].max() for i in range(len(c))])
        ll14 = np.array([self.lows[max(0,  i - 13):i + 1].min() for i in range(len(c))])
        willr = (hh14 - c) / (hh14 - ll14 + 1e-8) * -100

        return {
            "rsi_14":       round(float(rsi_val), 2),
            "rsi_signal":   "Overbought" if rsi_val > 70 else ("Oversold" if rsi_val < 30 else "Neutral"),
            "macd":         round(float(macd_line[-1]), 4),
            "macd_signal":  round(float(signal_line[-1]), 4),
            "macd_hist":    round(float(macd_hist[-1]), 4),
            "macd_cross":   "Bullish" if macd_line[-1] > signal_line[-1] else "Bearish",
            "stoch_k":      round(float(stoch_k[-1]), 2),
            "stoch_d":      round(float(stoch_d[-1]), 2),
            "stoch_signal": "Overbought" if stoch_k[-1] > 80 else ("Oversold" if stoch_k[-1] < 20 else "Neutral"),
            "cci_20":       round(float(cci[-1]), 2),
            "williams_r":   round(float(willr[-1]), 2),
        }

    # ── Volatility ────────────────────────────────────────────────────────────

    def volatility(self) -> dict:
        c = self.closes

        # ATR
        tr   = np.maximum(self.highs - self.lows,
               np.maximum(np.abs(self.highs - np.roll(c, 1)),
                          np.abs(self.lows  - np.roll(c, 1))))
        atr14 = float(self._rolling_mean(tr, 14)[-1])

        # Bollinger Bands
        ma20  = float(self._rolling_mean(c, 20)[-1])
        std20 = float(c[-20:].std()) if len(c) >= 20 else 0
        bb_up = ma20 + 2 * std20
        bb_lo = ma20 - 2 * std20
        bb_w  = (bb_up - bb_lo) / (ma20 + 1e-8) * 100
        bb_pct = (c[-1] - bb_lo) / (bb_up - bb_lo + 1e-8) * 100

        # Historical volatility (annualised)
        if len(c) >= 21:
            log_ret = np.log(c[-21:] / c[-22:-1]) if len(c) >= 22 else np.zeros(20)
            hv = float(log_ret.std() * np.sqrt(252) * 100)
        else:
            hv = 0.0

        return {
            "atr_14":       round(atr14, 2),
            "bb_upper":     round(bb_up, 2),
            "bb_middle":    round(ma20, 2),
            "bb_lower":     round(bb_lo, 2),
            "bb_width_pct": round(bb_w, 2),
            "bb_percent":   round(bb_pct, 2),
            "bb_signal":    "Overbought" if bb_pct > 80 else ("Oversold" if bb_pct < 20 else "Neutral"),
            "hist_vol_ann":  round(hv, 2),
        }

    # ── Volume ────────────────────────────────────────────────────────────────

    def volume_indicators(self) -> dict:
        c, v = self.closes, self.volumes
        vol_sma20 = float(self._rolling_mean(v, 20)[-1]) if len(v) >= 20 else float(v.mean())

        # OBV
        obv = np.zeros(len(c))
        for i in range(1, len(c)):
            if c[i] > c[i - 1]:   obv[i] = obv[i - 1] + v[i]
            elif c[i] < c[i - 1]: obv[i] = obv[i - 1] - v[i]
            else:                   obv[i] = obv[i - 1]

        # VWAP (last 20 days rolling)
        tp   = (self.highs + self.lows + c) / 3
        vwap = float(np.sum(tp[-20:] * v[-20:]) / (np.sum(v[-20:]) + 1e-8))

        return {
            "volume":           int(v[-1]),
            "volume_sma_20":    int(vol_sma20),
            "volume_ratio":     round(float(v[-1] / (vol_sma20 + 1e-8)), 2),
            "volume_signal":    "High" if v[-1] > vol_sma20 * 1.5 else ("Low" if v[-1] < vol_sma20 * 0.5 else "Normal"),
            "obv":              round(float(obv[-1]), 0),
            "obv_trend":        "Rising" if obv[-1] > obv[-5] else "Falling",
            "vwap":             round(vwap, 2),
            "price_vs_vwap":    "Above" if c[-1] > vwap else "Below",
        }

    # ── Trend ─────────────────────────────────────────────────────────────────

    def trend_indicators(self) -> dict:
        c = self.closes

        # ADX
        adx_val = self._adx(14)

        # Ichimoku (simplified)
        tenkan  = (self.highs[-9:].max()  + self.lows[-9:].min())  / 2 if len(c) >= 9  else c[-1]
        kijun   = (self.highs[-26:].max() + self.lows[-26:].min()) / 2 if len(c) >= 26 else c[-1]

        # Price momentum over 1m, 3m, 6m
        def pct_chg(n):
            return round((c[-1] - c[-n]) / c[-n] * 100, 2) if len(c) >= n else 0.0

        return {
            "adx_14":        round(adx_val, 2),
            "adx_trend":     "Strong" if adx_val > 25 else "Weak",
            "adx_direction": "Bullish" if c[-1] > c[-5] else "Bearish",
            "ichimoku_tenkan": round(float(tenkan), 2),
            "ichimoku_kijun":  round(float(kijun), 2),
            "price_vs_tenkan": "Above" if c[-1] > tenkan else "Below",
            "price_vs_kijun":  "Above" if c[-1] > kijun  else "Below",
            "momentum_1m":  pct_chg(21),
            "momentum_3m":  pct_chg(63),
            "momentum_6m":  pct_chg(126),
            "momentum_1y":  pct_chg(252),
        }

    # ── Support / Resistance ──────────────────────────────────────────────────

    def support_resistance(self) -> dict:
        c   = self.closes[-252:] if len(self.closes) >= 252 else self.closes
        h   = self.highs[-252:]  if len(self.highs)  >= 252 else self.highs
        lo  = self.lows[-252:]   if len(self.lows)   >= 252 else self.lows
        curr = float(c[-1])

        # Pivot points (classic)
        prev_h = float(h[-2])
        prev_l = float(lo[-2])
        prev_c = float(c[-2])
        pivot  = (prev_h + prev_l + prev_c) / 3
        r1 = 2 * pivot - prev_l
        r2 = pivot + (prev_h - prev_l)
        s1 = 2 * pivot - prev_h
        s2 = pivot - (prev_h - prev_l)

        # 52-week range
        high_52w = float(h.max())
        low_52w  = float(lo.min())

        return {
            "pivot":       round(pivot, 2),
            "resistance_1": round(r1, 2),
            "resistance_2": round(r2, 2),
            "support_1":    round(s1, 2),
            "support_2":    round(s2, 2),
            "high_52w":     round(high_52w, 2),
            "low_52w":      round(low_52w, 2),
            "position_52w": round((curr - low_52w) / (high_52w - low_52w + 1e-8) * 100, 1),
        }

    # ── Summary signal ────────────────────────────────────────────────────────

    def summary_signal(self) -> dict:
        try:
            ma    = self.moving_averages()
            mom   = self.momentum()
            vol   = self.volatility()
            trend = self.trend_indicators()
            c     = float(self.closes[-1])

            buy_signals, sell_signals = 0, 0

            # MA signals
            for sig in ma["signals"].values():
                if sig == "BUY":  buy_signals  += 1
                else:             sell_signals += 1

            # RSI
            if mom["rsi_14"] < 35:   buy_signals  += 2
            elif mom["rsi_14"] > 65: sell_signals += 2

            # MACD
            if mom["macd_cross"] == "Bullish": buy_signals  += 1
            else:                              sell_signals += 1

            # BB
            if vol["bb_signal"] == "Oversold":   buy_signals  += 1
            elif vol["bb_signal"] == "Overbought": sell_signals += 1

            total  = buy_signals + sell_signals
            buy_pct = round(buy_signals / total * 100, 0) if total else 50

            overall = "STRONG BUY"  if buy_pct >= 75 else \
                      "BUY"         if buy_pct >= 60 else \
                      "STRONG SELL" if buy_pct <= 25 else \
                      "SELL"        if buy_pct <= 40 else "NEUTRAL"

            return {
                "overall":        overall,
                "buy_signals":    buy_signals,
                "sell_signals":   sell_signals,
                "buy_pct":        int(buy_pct),
                "rsi":            mom["rsi_14"],
                "macd_cross":     mom["macd_cross"],
                "trend_strength": trend["adx_trend"],
            }
        except Exception:
            return {"overall": "NEUTRAL", "buy_signals": 0, "sell_signals": 0, "buy_pct": 50}

    # ── Helper math ───────────────────────────────────────────────────────────

    def _rsi(self, period: int) -> float:
        c = self.closes
        delta = np.diff(c, prepend=c[0])
        gain  = np.where(delta > 0, delta, 0.0)
        loss  = np.where(delta < 0, -delta, 0.0)
        avg_g = self._rolling_mean(gain, period)[-1]
        avg_l = self._rolling_mean(loss, period)[-1]
        rs    = avg_g / (avg_l + 1e-8)
        return 100 - 100 / (1 + rs)

    def _ema_series(self, arr: np.ndarray, span: int) -> np.ndarray:
        k, out = 2 / (span + 1), arr.copy().astype(np.float64)
        for i in range(1, len(arr)):
            out[i] = arr[i] * k + out[i - 1] * (1 - k)
        return out

    def _rolling_mean(self, arr: np.ndarray, w: int) -> np.ndarray:
        out = np.full_like(arr, np.nan, dtype=np.float64)
        for i in range(w - 1, len(arr)):
            out[i] = arr[i - w + 1 : i + 1].mean()
        return out

    def _adx(self, period: int) -> float:
        h, l, c = self.highs, self.lows, self.closes
        if len(c) < period + 1:
            return 0.0
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        dm_plus  = np.where((h - np.roll(h, 1)) > (np.roll(l, 1) - l), np.maximum(h - np.roll(h, 1), 0), 0)
        dm_minus = np.where((np.roll(l, 1) - l) > (h - np.roll(h, 1)), np.maximum(np.roll(l, 1) - l, 0), 0)
        atr  = self._rolling_mean(tr, period)
        di_p = self._rolling_mean(dm_plus,  period) / (atr + 1e-8) * 100
        di_m = self._rolling_mean(dm_minus, period) / (atr + 1e-8) * 100
        dx   = np.abs(di_p - di_m) / (di_p + di_m + 1e-8) * 100
        adx  = self._rolling_mean(dx, period)
        return float(adx[-1]) if not np.isnan(adx[-1]) else 0.0
