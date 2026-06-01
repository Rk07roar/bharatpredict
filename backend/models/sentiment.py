"""
models/sentiment.py
News & social sentiment analyzer for Indian stocks.
Uses NewsAPI / RSS feeds + VADER + keyword scoring.
"""

import re
import math
import random
import hashlib
from datetime import datetime, timedelta

try:
    import feedparser
    FEEDPARSER_AVAILABLE = True
except ImportError:
    FEEDPARSER_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

# Indian financial news RSS feeds
RSS_FEEDS = [
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.livemint.com/rss/markets",
    "https://feeds.feedburner.com/ndtvprofit-latest",
]

BULLISH_KEYWORDS = [
    "surge", "rally", "gain", "jump", "soar", "record high", "breakout",
    "upgrade", "buy", "outperform", "strong", "beat", "profit", "growth",
    "expansion", "acquisition", "dividend", "buyback", "bullish", "positive",
    "मजबूत", "तेजी", "उछाल",  # Hindi
]

BEARISH_KEYWORDS = [
    "fall", "drop", "decline", "plunge", "crash", "sell", "underperform",
    "downgrade", "loss", "weak", "miss", "cut", "reduce", "bearish", "negative",
    "regulatory", "fraud", "investigation", "debt", "default", "layoff",
    "गिरावट", "कमजोर", "मंदी",  # Hindi
]

SECTOR_MAP = {
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "SBIN": "Banking",
    "KOTAKBANK": "Banking", "AXISBANK": "Banking", "INDUSINDBK": "Banking",
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma", "DIVISLAB": "Pharma",
    "MARUTI": "Auto", "TATAMOTORS": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "EICHERMOT": "Auto",
    "ITC": "FMCG", "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
}


class SentimentAnalyzer:

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None

    # ── Main entry point ──────────────────────────────────────────────────────

    def analyze(self, symbol: str) -> dict:
        articles = self._fetch_articles(symbol)
        if not articles:
            articles = self._synthetic_articles(symbol)

        scored = [self._score_article(a, symbol) for a in articles]
        scored = [s for s in scored if s is not None]

        if not scored:
            return self._neutral_result(symbol)

        # Aggregate
        compound_scores = [s["compound"] for s in scored]
        avg_compound    = sum(compound_scores) / len(compound_scores)
        bullish_count   = sum(1 for s in scored if s["label"] == "BULLISH")
        bearish_count   = sum(1 for s in scored if s["label"] == "BEARISH")
        neutral_count   = len(scored) - bullish_count - bearish_count

        overall_label = (
            "BULLISH"  if avg_compound >  0.10 else
            "BEARISH"  if avg_compound < -0.10 else
            "NEUTRAL"
        )

        # Convert compound [-1,1] → sentiment score [0,100]
        sentiment_score = round((avg_compound + 1) / 2 * 100, 1)
        fear_greed      = self._fear_greed_index(scored)

        return {
            "model":           "Sentiment",
            "symbol":          symbol,
            "overall":         overall_label,
            "sentiment_score": sentiment_score,     # 0=extreme fear, 100=extreme greed
            "compound":        round(avg_compound, 4),
            "articles_analyzed": len(scored),
            "breakdown": {
                "bullish": bullish_count,
                "bearish": bearish_count,
                "neutral": neutral_count,
            },
            "fear_greed_index": fear_greed,
            "top_articles":    scored[:5],
            "signal":          overall_label,
            "change_pct":      round(avg_compound * 3.5, 2),  # sentiment-implied move
            "timestamp":       datetime.now().isoformat(),
        }

    # ── Fetching ──────────────────────────────────────────────────────────────

    def _fetch_articles(self, symbol: str) -> list:
        articles = []
        if not FEEDPARSER_AVAILABLE:
            return articles

        query_terms = [symbol, SECTOR_MAP.get(symbol, symbol)]

        for feed_url in RSS_FEEDS[:2]:     # limit to 2 feeds for speed
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:20]:
                    title   = getattr(entry, "title", "")
                    summary = getattr(entry, "summary", "")
                    text    = f"{title} {summary}"

                    # Only include if stock symbol or sector mentioned
                    if any(t.lower() in text.lower() for t in query_terms):
                        articles.append({
                            "title":   title,
                            "summary": summary,
                            "source":  feed.feed.get("title", "News"),
                            "date":    getattr(entry, "published", datetime.now().isoformat()),
                        })
            except Exception:
                pass
        return articles[:15]

    # ── Synthetic articles for demo / offline mode ────────────────────────────

    def _synthetic_articles(self, symbol: str) -> list:
        """
        Generate deterministic synthetic news based on symbol hash.
        This gives consistent results per symbol without real API calls.
        """
        seed = int(hashlib.md5(symbol.encode()).hexdigest()[:8], 16) % 1000
        random.seed(seed)

        templates_bullish = [
            f"{symbol} posts strong quarterly results, beats estimates",
            f"Analysts upgrade {symbol} with higher target price",
            f"{symbol} announces strategic expansion plans",
            f"FII inflows boost {symbol} shares to new high",
            f"{symbol} signs major deal worth ₹500 crore",
            f"Positive outlook for {symbol} amid sector tailwinds",
        ]
        templates_bearish = [
            f"{symbol} faces margin pressure in Q2 results",
            f"Analysts cut target price on {symbol}",
            f"Regulatory scrutiny impacts {symbol} operations",
            f"FII selling puts {symbol} under pressure",
            f"{symbol} reports lower-than-expected revenue",
        ]
        templates_neutral = [
            f"{symbol} in focus ahead of quarterly earnings",
            f"Market watches {symbol} amid mixed sector signals",
            f"{symbol} announces board meeting for dividend decision",
        ]

        articles = []
        for t in random.sample(templates_bullish, min(3, len(templates_bullish))):
            articles.append({"title": t, "summary": t, "source": "Market Wire", "date": _today()})
        for t in random.sample(templates_bearish, min(2, len(templates_bearish))):
            articles.append({"title": t, "summary": t, "source": "Market Wire", "date": _today()})
        for t in templates_neutral[:2]:
            articles.append({"title": t, "summary": t, "source": "Market Wire", "date": _today()})

        random.shuffle(articles)
        return articles

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_article(self, article: dict, symbol: str) -> dict | None:
        text = f"{article.get('title', '')} {article.get('summary', '')}".lower()
        if not text.strip():
            return None

        # VADER score
        if self.vader:
            vs       = self.vader.polarity_scores(text)
            compound = vs["compound"]
        else:
            compound = self._keyword_score(text)

        # Keyword boost
        bull_hits = sum(1 for kw in BULLISH_KEYWORDS if kw.lower() in text)
        bear_hits = sum(1 for kw in BEARISH_KEYWORDS if kw.lower() in text)
        keyword_delta = (bull_hits - bear_hits) * 0.05
        compound = max(-1, min(1, compound + keyword_delta))

        label = "BULLISH" if compound > 0.05 else ("BEARISH" if compound < -0.05 else "NEUTRAL")

        return {
            "title":    article.get("title", "")[:120],
            "source":   article.get("source", ""),
            "date":     str(article.get("date", ""))[:10],
            "compound": round(compound, 4),
            "label":    label,
        }

    def _keyword_score(self, text: str) -> float:
        bull = sum(1 for kw in BULLISH_KEYWORDS if kw.lower() in text)
        bear = sum(1 for kw in BEARISH_KEYWORDS if kw.lower() in text)
        total = bull + bear
        if total == 0:
            return 0.0
        return (bull - bear) / total

    def _fear_greed_index(self, scored: list) -> dict:
        """Simple fear & greed index (0=extreme fear, 100=extreme greed)."""
        avg = sum(s["compound"] for s in scored) / max(len(scored), 1)
        idx = round((avg + 1) / 2 * 100, 1)
        label = (
            "Extreme Greed" if idx >= 75 else
            "Greed"         if idx >= 55 else
            "Neutral"       if idx >= 45 else
            "Fear"          if idx >= 25 else
            "Extreme Fear"
        )
        return {"score": idx, "label": label}

    def _neutral_result(self, symbol: str) -> dict:
        return {
            "model":             "Sentiment",
            "symbol":            symbol,
            "overall":           "NEUTRAL",
            "sentiment_score":   50.0,
            "compound":          0.0,
            "articles_analyzed": 0,
            "breakdown":         {"bullish": 0, "bearish": 0, "neutral": 0},
            "fear_greed_index":  {"score": 50, "label": "Neutral"},
            "top_articles":      [],
            "signal":            "HOLD",
            "change_pct":        0.0,
            "timestamp":         datetime.now().isoformat(),
        }


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")
