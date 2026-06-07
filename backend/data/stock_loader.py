"""
data/stock_loader.py
Loads the complete NSE & BSE listed-stock universe.

NSE  : ~2 000 equities via EQUITY_L.csv (NSE archives)
BSE  : ~5 000+ equities via BSE API / scraped CSV

Results are cached in   backend/data/stock_lists/
and refreshed once every 24 hours at startup.
"""

import os, time, logging, requests, pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
_HERE       = Path(__file__).parent
LISTS_DIR   = _HERE / "stock_lists"
NSE_CACHE   = LISTS_DIR / "NSE_EQUITY_L.csv"
BSE_CACHE   = LISTS_DIR / "BSE_scrips.csv"
CACHE_TTL   = 86_400   # 24 hours

LISTS_DIR.mkdir(exist_ok=True)

# ── HTTP helpers ─────────────────────────────────────────────────────────────
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}


def _is_stale(path: Path) -> bool:
    if not path.exists():
        return True
    return (time.time() - path.stat().st_mtime) > CACHE_TTL


# ── NSE ──────────────────────────────────────────────────────────────────────
def _fetch_nse() -> bool:
    """Download NSE EQUITY_L.csv and save to cache. Returns True on success."""
    try:
        s = requests.Session()
        s.headers.update(_HEADERS)
        s.get("https://www.nseindia.com", timeout=15)
        time.sleep(0.5)
        r = s.get(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            timeout=30,
        )
        r.raise_for_status()
        NSE_CACHE.write_bytes(r.content)
        log.info("[NSE] Downloaded EQUITY_L.csv (%d bytes)", len(r.content))
        return True
    except Exception as exc:
        log.warning("[NSE] Download failed: %s — using cached file.", exc)
        return False


def load_nse() -> list[dict]:
    """Return list of {symbol, name, series, isin} for all NSE equities."""
    if _is_stale(NSE_CACHE):
        _fetch_nse()

    if not NSE_CACHE.exists():
        log.error("[NSE] No cache file available.")
        return []

    try:
        df = pd.read_csv(NSE_CACHE)
        df.columns = df.columns.str.strip()
        # Keep only EQ series (main board) + SME series
        if "SERIES" in df.columns:
            df = df[df["SERIES"].str.strip().isin(["EQ", "BE", "BZ", "SM", "ST"])]
        records = []
        for _, row in df.iterrows():
            sym = str(row.get("SYMBOL", "")).strip()
            name = str(row.get("NAME OF COMPANY", "")).strip()
            isin = str(row.get("ISIN NUMBER", "")).strip()
            if sym:
                records.append({"symbol": sym, "name": name, "isin": isin, "exchange": "NSE"})
        log.info("[NSE] Loaded %d equities from cache.", len(records))
        return records
    except Exception as exc:
        log.error("[NSE] Failed to parse cache: %s", exc)
        return []


# ── BSE ──────────────────────────────────────────────────────────────────────
def _fetch_bse() -> bool:
    """Attempt multiple BSE endpoints to download scrip list. Returns True on success."""

    endpoints = [
        # Endpoint 1: BSE API (sometimes open)
        {
            "url": (
                "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
                "?Group=&Scripcode=&industry=&segment=Equity&status=Active"
            ),
            "fmt": "json",
            "referer": "https://www.bseindia.com/",
        },
        # Endpoint 2: BSE market cap file (active equities)
        {
            "url": "https://api.bseindia.com/BseIndiaAPI/api/MarketCapData/w?flag=0&market=C",
            "fmt": "json",
            "referer": "https://www.bseindia.com/",
        },
    ]

    for ep in endpoints:
        try:
            hdrs = {**_HEADERS, "Referer": ep["referer"]}
            r = requests.get(ep["url"], headers=hdrs, timeout=25)
            r.raise_for_status()

            if ep["fmt"] == "json":
                data = r.json()
                # Flatten whichever key holds the list
                rows = data if isinstance(data, list) else None
                if rows is None:
                    for v in data.values():
                        if isinstance(v, list) and len(v) > 50:
                            rows = v
                            break
                if not rows or len(rows) < 50:
                    continue
                df = pd.DataFrame(rows)
                df.to_csv(BSE_CACHE, index=False)
                log.info("[BSE] Downloaded %d scrips from %s", len(df), ep["url"])
                return True
        except Exception as exc:
            log.debug("[BSE] Endpoint %s failed: %s", ep["url"], exc)

    log.warning("[BSE] All live endpoints failed — using cached file if available.")
    return False


# Reasonable BSE column name variants
_BSE_COL_MAP = {
    "scrip_cd":        "symbol",
    "scripcd":         "symbol",
    "scripcode":       "symbol",
    "sc_code":         "symbol",
    "scrip_name":      "name",
    "scripnm":         "name",
    "sc_name":         "name",
    "long_name":       "name",
    "company_name":    "name",
    "isin_no":         "isin",
    "isin":            "isin",
    "industry":        "sector",
    "sector_name":     "sector",
}


def load_bse() -> list[dict]:
    """Return list of {symbol, name, isin, sector} for all active BSE equities."""
    if _is_stale(BSE_CACHE):
        _fetch_bse()

    if not BSE_CACHE.exists():
        log.warning("[BSE] No cache available — returning empty list.")
        return []

    try:
        df = pd.read_csv(BSE_CACHE)
        df.columns = [c.lower().strip() for c in df.columns]
        df.rename(columns=_BSE_COL_MAP, inplace=True)

        records = []
        for _, row in df.iterrows():
            sym  = str(row.get("symbol", "")).strip()
            name = str(row.get("name",   "")).strip()
            isin = str(row.get("isin",   "")).strip()
            sect = str(row.get("sector", "")).strip()
            if sym and sym not in ("nan", ""):
                records.append({
                    "symbol":   sym,
                    "name":     name,
                    "isin":     isin,
                    "sector":   sect,
                    "exchange": "BSE",
                })
        log.info("[BSE] Loaded %d scrips from cache.", len(records))
        return records
    except Exception as exc:
        log.error("[BSE] Failed to parse BSE cache: %s", exc)
        return []


# ── Unified accessor ─────────────────────────────────────────────────────────
_cache: dict[str, list] = {}

def get_stock_list(exchange: str = "NSE") -> list[dict]:
    """
    Cached access — returns the full stock list for the given exchange.
    Reloads from disk/network at most once per process startup.
    """
    if exchange not in _cache:
        if exchange == "NSE":
            _cache["NSE"] = load_nse()
        elif exchange == "BSE":
            _cache["BSE"] = load_bse()
        else:
            return []
    return _cache[exchange]


def search_stocks(query: str, exchange: str = "NSE", limit: int = 20) -> list[dict]:
    """
    Fast substring search across symbol and name.
    Falls back to yfinance ticker lookup if no local match found.
    Returns up to `limit` matches.
    """
    q = query.strip().upper()
    stocks = get_stock_list(exchange)
    if not q:
        return stocks[:limit]

    results = [
        s for s in stocks
        if q in s["symbol"].upper() or q in s["name"].upper()
    ]
    if results:
        return results[:limit]

    # ── yfinance fallback: try common name variants ────────────────────────
    suffix = ".NS" if exchange == "NSE" else ".BO"
    candidates = []

    # Build candidate ticker symbols to try
    q_clean = q.replace(" ", "").replace("-", "")
    tries = [q_clean, q, q.replace(" ", "")]
    # Also try removing common words
    for drop in ("LIMITED", "LTD", "INDIA", "INDUSTRIES", "IDEA"):
        tries.append(q_clean.replace(drop, "").strip())

    import yfinance as yf
    for sym in dict.fromkeys(tries):  # deduplicate, preserve order
        if not sym:
            continue
        try:
            t = yf.Ticker(sym + suffix)
            info = t.fast_info
            price = float(info.last_price or 0)
            if price > 0:
                long_name = t.info.get("longName", sym)
                candidates.append({
                    "symbol":   sym,
                    "name":     long_name,
                    "isin":     "",
                    "sector":   t.info.get("sector", ""),
                    "exchange": exchange,
                })
                break  # found a valid ticker, stop trying
        except Exception:
            continue

    # Also try yfinance search (v0.2.x)
    if not candidates:
        try:
            hits = yf.Search(q, max_results=5).quotes
            for h in hits:
                sym_raw = h.get("symbol", "")
                if sym_raw.endswith(suffix.replace(".", "")):
                    sym_clean = sym_raw.replace(".NS", "").replace(".BO", "")
                    candidates.append({
                        "symbol":   sym_clean,
                        "name":     h.get("longname") or h.get("shortname") or sym_clean,
                        "isin":     "",
                        "sector":   h.get("sector", ""),
                        "exchange": exchange,
                    })
        except Exception:
            pass

    return candidates[:limit]
