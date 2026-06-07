"""
data/fetcher.py
Fetches real-time and historical data for NSE & BSE stocks using yfinance.
NSE suffix: .NS  |  BSE suffix: .BO

Stock universe (all NSE + BSE listed equities) is loaded dynamically via
data/stock_loader.py — no more hardcoded list.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime
from functools import lru_cache

from data.stock_loader import search_stocks as _search_stocks, get_stock_list as _get_stock_list

PERIOD_MAP = {
    "1d":  ("5d",  "1m"),
    "1w":  ("1mo", "15m"),
    "1m":  ("3mo", "1d"),
    "3m":  ("6mo", "1d"),
    "6m":  ("1y",  "1d"),
    "1y":  ("2y",  "1d"),
    "2y":  ("3y",  "1wk"),
    "5y":  ("5y",  "1wk"),
}


def _ticker(symbol: str, exchange: str) -> str:
    """Convert symbol + exchange to yfinance ticker string."""
    if exchange == "BSE":
        return f"{symbol}.BO"
    # Handle special NSE index names
    if symbol in ("NIFTY50",):
        return "^NSEI"
    if symbol == "BANKNIFTY":
        return "^NSEBANK"
    return f"{symbol}.NS"


class StockDataFetcher:

    def search(self, query: str, exchange: str = "NSE") -> list:
        return _search_stocks(query, exchange, limit=20)

    def get_quote(self, symbol: str, exchange: str = "NSE") -> dict:
        ticker_str = _ticker(symbol, exchange)
        t = yf.Ticker(ticker_str)
        info = t.fast_info

        price     = float(info.last_price or 0)
        prev_close = float(info.previous_close or price)
        change    = price - prev_close
        change_pct = (change / prev_close * 100) if prev_close else 0

        return {
            "symbol":      symbol,
            "exchange":    exchange,
            "price":       round(price, 2),
            "change":      round(change, 2),
            "change_pct":  round(change_pct, 2),
            "open":        round(float(info.open or 0), 2),
            "high":        round(float(info.day_high or 0), 2),
            "low":         round(float(info.day_low or 0), 2),
            "volume":      int(info.three_month_average_volume or 0),
            "market_cap":  float(info.market_cap or 0),
            "52w_high":    round(float(info.fifty_two_week_high or 0), 2),
            "52w_low":     round(float(info.fifty_two_week_low or 0), 2),
            "currency":    "INR",
            "timestamp":   datetime.now().isoformat(),
        }

    def get_historical(self, symbol: str, exchange: str = "NSE",
                       period: str = "1y", interval: str = "1d") -> dict:
        ticker_str = _ticker(symbol, exchange)
        t = yf.Ticker(ticker_str)

        df = t.history(period=period, interval=interval, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data found for {symbol} on {exchange}")

        df = df.reset_index()
        # Normalize column names
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        date_col = "date" if "date" in df.columns else "datetime"

        records = []
        for _, row in df.iterrows():
            ts = row[date_col]
            if hasattr(ts, "timestamp"):
                ts_str = ts.strftime("%Y-%m-%d")
            else:
                ts_str = str(ts)[:10]
            records.append({
                "date":   ts_str,
                "open":   round(float(row["open"]),   2),
                "high":   round(float(row["high"]),   2),
                "low":    round(float(row["low"]),    2),
                "close":  round(float(row["close"]),  2),
                "volume": int(row.get("volume", 0)),
            })

        info = t.fast_info
        return {
            "symbol":   symbol,
            "exchange": exchange,
            "period":   period,
            "interval": interval,
            "data":     records,
            "meta": {
                "name":       t.info.get("longName", symbol),
                "sector":     t.info.get("sector", "N/A"),
                "industry":   t.info.get("industry", "N/A"),
                "market_cap": float(info.market_cap or 0),
                "currency":   "INR",
            }
        }
