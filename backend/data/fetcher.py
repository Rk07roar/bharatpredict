"""
data/fetcher.py
Fetches real-time and historical data for NSE & BSE stocks using yfinance.
NSE suffix: .NS  |  BSE suffix: .BO
"""

import yfinance as yf
import pandas as pd
from datetime import datetime
from functools import lru_cache

# Popular Indian stocks for search autocomplete
STOCK_DB = {
    "NSE": [
        {"symbol": "RELIANCE",   "name": "Reliance Industries",      "sector": "Energy"},
        {"symbol": "TCS",        "name": "Tata Consultancy Services", "sector": "IT"},
        {"symbol": "HDFCBANK",   "name": "HDFC Bank",                 "sector": "Banking"},
        {"symbol": "INFY",       "name": "Infosys",                   "sector": "IT"},
        {"symbol": "ICICIBANK",  "name": "ICICI Bank",                "sector": "Banking"},
        {"symbol": "HINDUNILVR", "name": "Hindustan Unilever",        "sector": "FMCG"},
        {"symbol": "SBIN",       "name": "State Bank of India",       "sector": "Banking"},
        {"symbol": "BHARTIARTL", "name": "Bharti Airtel",             "sector": "Telecom"},
        {"symbol": "ITC",        "name": "ITC Ltd",                   "sector": "FMCG"},
        {"symbol": "KOTAKBANK",  "name": "Kotak Mahindra Bank",       "sector": "Banking"},
        {"symbol": "LT",         "name": "Larsen & Toubro",           "sector": "Engineering"},
        {"symbol": "AXISBANK",   "name": "Axis Bank",                 "sector": "Banking"},
        {"symbol": "ASIANPAINT", "name": "Asian Paints",              "sector": "Consumer"},
        {"symbol": "MARUTI",     "name": "Maruti Suzuki",             "sector": "Auto"},
        {"symbol": "BAJFINANCE", "name": "Bajaj Finance",             "sector": "NBFC"},
        {"symbol": "WIPRO",      "name": "Wipro",                     "sector": "IT"},
        {"symbol": "ULTRACEMCO", "name": "UltraTech Cement",          "sector": "Cement"},
        {"symbol": "TITAN",      "name": "Titan Company",             "sector": "Consumer"},
        {"symbol": "SUNPHARMA",  "name": "Sun Pharmaceutical",        "sector": "Pharma"},
        {"symbol": "TATAMOTORS", "name": "Tata Motors",               "sector": "Auto"},
        {"symbol": "TECHM",      "name": "Tech Mahindra",             "sector": "IT"},
        {"symbol": "NESTLEIND",  "name": "Nestle India",              "sector": "FMCG"},
        {"symbol": "POWERGRID",  "name": "Power Grid Corp",           "sector": "Utilities"},
        {"symbol": "NTPC",       "name": "NTPC",                      "sector": "Utilities"},
        {"symbol": "ONGC",       "name": "Oil & Natural Gas Corp",    "sector": "Energy"},
        {"symbol": "HCLTECH",    "name": "HCL Technologies",          "sector": "IT"},
        {"symbol": "TATASTEEL",  "name": "Tata Steel",                "sector": "Metals"},
        {"symbol": "ADANIENT",   "name": "Adani Enterprises",         "sector": "Conglomerate"},
        {"symbol": "ADANIPORTS", "name": "Adani Ports",               "sector": "Infrastructure"},
        {"symbol": "CIPLA",      "name": "Cipla",                     "sector": "Pharma"},
        {"symbol": "DRREDDY",    "name": "Dr. Reddy's Laboratories",  "sector": "Pharma"},
        {"symbol": "EICHERMOT",  "name": "Eicher Motors",             "sector": "Auto"},
        {"symbol": "INDUSINDBK", "name": "IndusInd Bank",             "sector": "Banking"},
        {"symbol": "M&M",        "name": "Mahindra & Mahindra",       "sector": "Auto"},
        {"symbol": "BAJAJ-AUTO", "name": "Bajaj Auto",                "sector": "Auto"},
        {"symbol": "HINDALCO",   "name": "Hindalco Industries",       "sector": "Metals"},
        {"symbol": "JSWSTEEL",   "name": "JSW Steel",                 "sector": "Metals"},
        {"symbol": "VEDL",       "name": "Vedanta",                   "sector": "Metals"},
        {"symbol": "GRASIM",     "name": "Grasim Industries",         "sector": "Diversified"},
        {"symbol": "COALINDIA",  "name": "Coal India",                "sector": "Mining"},
        {"symbol": "DIVISLAB",   "name": "Divi's Laboratories",       "sector": "Pharma"},
        {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals",          "sector": "Healthcare"},
        {"symbol": "BRITANNIA",  "name": "Britannia Industries",      "sector": "FMCG"},
        {"symbol": "BPCL",       "name": "BPCL",                      "sector": "Energy"},
        {"symbol": "TATACONSUM", "name": "Tata Consumer Products",    "sector": "FMCG"},
        {"symbol": "NIFTY50",    "name": "Nifty 50 Index",            "sector": "Index"},
        {"symbol": "BANKNIFTY",  "name": "Bank Nifty Index",          "sector": "Index"},
    ],
    "BSE": [
        {"symbol": "500325",  "name": "Reliance Industries",          "sector": "Energy"},
        {"symbol": "532540",  "name": "Tata Consultancy Services",    "sector": "IT"},
        {"symbol": "500180",  "name": "HDFC Bank",                    "sector": "Banking"},
        {"symbol": "500209",  "name": "Infosys",                      "sector": "IT"},
        {"symbol": "532174",  "name": "ICICI Bank",                   "sector": "Banking"},
        {"symbol": "500696",  "name": "Hindustan Unilever",           "sector": "FMCG"},
        {"symbol": "500112",  "name": "State Bank of India",          "sector": "Banking"},
        {"symbol": "532454",  "name": "Bharti Airtel",                "sector": "Telecom"},
        {"symbol": "500875",  "name": "ITC Ltd",                      "sector": "FMCG"},
        {"symbol": "500247",  "name": "Kotak Mahindra Bank",          "sector": "Banking"},
        {"symbol": "500510",  "name": "Larsen & Toubro",              "sector": "Engineering"},
        {"symbol": "532215",  "name": "Axis Bank",                    "sector": "Banking"},
        {"symbol": "500820",  "name": "Asian Paints",                 "sector": "Consumer"},
        {"symbol": "532500",  "name": "Maruti Suzuki",                "sector": "Auto"},
        {"symbol": "500034",  "name": "Bajaj Finance",                "sector": "NBFC"},
        {"symbol": "507685",  "name": "Wipro",                        "sector": "IT"},
        {"symbol": "532538",  "name": "UltraTech Cement",             "sector": "Cement"},
        {"symbol": "500114",  "name": "Titan Company",                "sector": "Consumer"},
        {"symbol": "524715",  "name": "Sun Pharmaceutical",           "sector": "Pharma"},
        {"symbol": "500570",  "name": "Tata Motors",                  "sector": "Auto"},
        {"symbol": "532755",  "name": "Tech Mahindra",                "sector": "IT"},
        {"symbol": "500790",  "name": "Nestle India",                 "sector": "FMCG"},
        {"symbol": "532898",  "name": "Power Grid Corp",              "sector": "Utilities"},
        {"symbol": "532555",  "name": "NTPC",                         "sector": "Utilities"},
        {"symbol": "500312",  "name": "ONGC",                         "sector": "Energy"},
        {"symbol": "532281",  "name": "HCL Technologies",             "sector": "IT"},
        {"symbol": "500470",  "name": "Tata Steel",                   "sector": "Metals"},
        {"symbol": "512599",  "name": "Adani Enterprises",            "sector": "Conglomerate"},
        {"symbol": "532921",  "name": "Adani Ports",                  "sector": "Infrastructure"},
        {"symbol": "500087",  "name": "Cipla",                        "sector": "Pharma"},
        {"symbol": "500124",  "name": "Dr. Reddy's Laboratories",     "sector": "Pharma"},
        {"symbol": "505200",  "name": "Eicher Motors",                "sector": "Auto"},
        {"symbol": "532187",  "name": "IndusInd Bank",                "sector": "Banking"},
        {"symbol": "500520",  "name": "Mahindra & Mahindra",          "sector": "Auto"},
    ]
}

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
        db = STOCK_DB.get(exchange, STOCK_DB["NSE"])
        if not query:
            return db[:20]
        return [s for s in db if query in s["symbol"] or query in s["name"].upper()][:15]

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
