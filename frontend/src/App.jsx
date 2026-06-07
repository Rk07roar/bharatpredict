import { useState, useEffect, useCallback, useRef } from "react";
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, ReferenceLine, ComposedChart
} from "recharts";

// ── Constants ──────────────────────────────────────────────────────────────
const API_BASE = "http://localhost:5000/api";

const POPULAR_STOCKS = [
  { symbol: "RELIANCE", name: "Reliance Industries", sector: "Energy" },
  { symbol: "TCS",      name: "Tata Consultancy",    sector: "IT" },
  { symbol: "HDFCBANK", name: "HDFC Bank",           sector: "Banking" },
  { symbol: "INFY",     name: "Infosys",             sector: "IT" },
  { symbol: "ICICIBANK",name: "ICICI Bank",          sector: "Banking" },
  { symbol: "SBIN",     name: "State Bank of India", sector: "Banking" },
  { symbol: "ITC",      name: "ITC Ltd",             sector: "FMCG" },
  { symbol: "WIPRO",    name: "Wipro",               sector: "IT" },
  { symbol: "MARUTI",   name: "Maruti Suzuki",       sector: "Auto" },
  { symbol: "TITAN",    name: "Titan Company",       sector: "Consumer" },
  { symbol: "BAJFINANCE","name":"Bajaj Finance",     sector: "NBFC" },
  { symbol: "ADANIENT", name: "Adani Enterprises",   sector: "Conglomerate" },
];

const HORIZONS = [
  { value: "1d", label: "1 Day" },
  { value: "1w", label: "1 Week" },
  { value: "1m", label: "1 Month" },
  { value: "3m", label: "3 Months" },
  { value: "6m", label: "6 Months" },
  { value: "1y", label: "1 Year" },
];

const SIGNAL_COLORS = {
  BUY: "#16a34a", SELL: "#dc2626", HOLD: "#d97706",
  BULLISH: "#16a34a", BEARISH: "#dc2626", NEUTRAL: "#d97706",
  "STRONG BUY": "#065f46", "STRONG SELL": "#7f1d1d",
};

const MODEL_COLORS = {
  lstm: "#6366f1", arima: "#f59e0b", ml: "#10b981", sentiment: "#ec4899", ensemble: "#3b82f6"
};

const fmt = (n, dec = 2) => n == null ? "—" : Number(n).toLocaleString("en-IN", { minimumFractionDigits: dec, maximumFractionDigits: dec });
const fmtPct = (n) => n == null ? "—" : `${n > 0 ? "+" : ""}${fmt(n)}%`;
const fmtCr = (n) => n > 1e11 ? `₹${(n / 1e11).toFixed(2)}L Cr` : n > 1e7 ? `₹${(n / 1e7).toFixed(2)} Cr` : `₹${fmt(n, 0)}`;

// ── Mock data for demo mode (when backend is offline) ─────────────────────
function generateMockData(symbol) {
  const seed = symbol.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
  const rng  = (min, max) => min + ((seed * 9301 + 49297) % 233280) / 233280 * (max - min);

  const basePrice = 500 + (seed % 3000);
  const data = [];
  let price = basePrice;
  const now = new Date();

  for (let i = 365; i >= 0; i--) {
    const d = new Date(now);
    d.setDate(d.getDate() - i);
    if (d.getDay() === 0 || d.getDay() === 6) continue;
    const change = (Math.sin(i * 0.1 + seed) * 0.015 + (Math.random() - 0.49) * 0.02);
    price = price * (1 + change);
    data.push({
      date:   d.toISOString().slice(0, 10),
      open:   +(price * 0.998).toFixed(2),
      high:   +(price * 1.012).toFixed(2),
      low:    +(price * 0.988).toFixed(2),
      close:  +price.toFixed(2),
      volume: Math.floor(1e6 + Math.random() * 9e6),
    });
  }

  const current = data[data.length - 1].close;
  const drift   = (seed % 10 - 4) * 0.003;

  const forecast = [];
  let fp = current;
  const lastDate = new Date(data[data.length - 1].date);
  for (let i = 1; i <= 30; i++) {
    const fd = new Date(lastDate);
    fd.setDate(fd.getDate() + i);
    if (fd.getDay() === 0 || fd.getDay() === 6) continue;
    fp = fp * (1 + drift + (Math.random() - 0.48) * 0.015);
    forecast.push({ date: fd.toISOString().slice(0, 10), price: +fp.toFixed(2) });
  }

  const target = forecast[forecast.length - 1]?.price ?? current;
  const chgPct = (target - current) / current * 100;

  return {
    symbol, exchange: "NSE",
    current_price: current,
    meta: { name: symbol, sector: "—", market_cap: basePrice * 1e8 },
    historical: data,
    ensemble: {
      target_price: +target.toFixed(2),
      current_price: current,
      change_pct: +chgPct.toFixed(2),
      signal: chgPct > 3 ? "BUY" : chgPct < -3 ? "SELL" : "HOLD",
      conviction: "Medium",
      agreement_pct: 60 + (seed % 30),
      risk_level: "Medium",
      confidence_lo: +(target * 0.92).toFixed(2),
      confidence_hi: +(target * 1.08).toFixed(2),
      forecast,
    },
    predictions: {
      lstm:  { signal: chgPct > 2 ? "BUY" : "HOLD", target_price: +(current * (1 + chgPct * 0.9 / 100)).toFixed(2), change_pct: +(chgPct * 0.9).toFixed(2), model: "LSTM", model_variant: "Bidirectional LSTM", forecast },
      arima: { signal: chgPct > 1 ? "BUY" : "HOLD", target_price: +(current * (1 + chgPct * 0.7 / 100)).toFixed(2), change_pct: +(chgPct * 0.7).toFixed(2), model: "ARIMA", model_variant: "ARIMA(2,1,2)", forecast },
      ml:    { signal: chgPct > 3 ? "BUY" : "HOLD", target_price: +(current * (1 + chgPct * 1.1 / 100)).toFixed(2), change_pct: +(chgPct * 1.1).toFixed(2), model: "ML", model_variant: "RF+XGBoost", forecast },
      sentiment: { overall: chgPct > 0 ? "BULLISH" : "BEARISH", sentiment_score: 45 + (seed % 30), signal: chgPct > 0 ? "BUY" : "SELL", change_pct: +(chgPct * 0.5).toFixed(2), fear_greed_index: { score: 50 + (seed % 20), label: "Neutral" }, articles_analyzed: 8, breakdown: { bullish: 5, bearish: 2, neutral: 1 }, top_articles: [] },
    },
    technicals: {
      moving_averages: { sma_20: +(current * 0.98).toFixed(2), sma_50: +(current * 0.95).toFixed(2), sma_200: +(current * 0.88).toFixed(2), ema_9: +(current * 0.995).toFixed(2), signals: { sma_20: "BUY", sma_50: "BUY", sma_200: "BUY" } },
      momentum: { rsi_14: 45 + (seed % 30), macd: 2.5, macd_signal: 1.8, macd_hist: 0.7, macd_cross: "Bullish", stoch_k: 55, stoch_d: 50, cci_20: 80, williams_r: -40 },
      volatility: { atr_14: +(current * 0.018).toFixed(2), bb_upper: +(current * 1.04).toFixed(2), bb_middle: +(current * 1.0).toFixed(2), bb_lower: +(current * 0.96).toFixed(2), bb_percent: 65, hist_vol_ann: 22 + (seed % 15) },
      volume: { volume: 4500000, volume_sma_20: 4000000, volume_ratio: 1.12, obv_trend: "Rising", vwap: +(current * 0.997).toFixed(2), price_vs_vwap: "Above" },
      trend: { adx_14: 25 + (seed % 15), adx_trend: "Strong", adx_direction: "Bullish", momentum_1m: +(Math.random() * 8 - 3).toFixed(2), momentum_3m: +(Math.random() * 15 - 5).toFixed(2), momentum_6m: +(Math.random() * 25 - 8).toFixed(2) },
      support_resistance: { pivot: +(current * 0.99).toFixed(2), resistance_1: +(current * 1.03).toFixed(2), resistance_2: +(current * 1.06).toFixed(2), support_1: +(current * 0.97).toFixed(2), support_2: +(current * 0.94).toFixed(2), high_52w: +(current * 1.35).toFixed(2), low_52w: +(current * 0.65).toFixed(2), position_52w: 55 + (seed % 20) },
      summary: { overall: chgPct > 2 ? "BUY" : chgPct < -2 ? "SELL" : "NEUTRAL", buy_signals: 7, sell_signals: 3, buy_pct: 70, rsi: 55 },
    },
    demo: true,
  };
}

// ── Sub-components ─────────────────────────────────────────────────────────

function SignalBadge({ signal, size = "sm" }) {
  const color = SIGNAL_COLORS[signal] || "#6b7280";
  const pad   = size === "lg" ? "8px 20px" : "3px 10px";
  const fs    = size === "lg" ? 15 : 12;
  return (
    <span style={{ background: color + "20", color, border: `1px solid ${color}40`, borderRadius: 6, padding: pad, fontSize: fs, fontWeight: 500, letterSpacing: "0.03em" }}>
      {signal}
    </span>
  );
}

function MetricCard({ label, value, sub, color, small }) {
  return (
    <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "14px 16px", minWidth: 0 }}>
      <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: small ? 18 : 22, fontWeight: 500, color: color || "var(--color-text-primary)", lineHeight: 1.2 }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginTop: 3 }}>{sub}</div>}
    </div>
  );
}

function ModelCard({ modelKey, data }) {
  if (!data) return null;
  const color = MODEL_COLORS[modelKey] || "#6b7280";
  const isSentiment = modelKey === "sentiment";

  return (
    <div style={{ background: "var(--color-background-primary)", border: "0.5px solid var(--color-border-tertiary)", borderRadius: 10, padding: "14px 16px", borderTop: `3px solid ${color}` }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <div>
          <div style={{ fontWeight: 500, fontSize: 14 }}>{data.model || modelKey.toUpperCase()}</div>
          <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>{data.model_variant || "—"}</div>
        </div>
        <SignalBadge signal={data.signal || data.overall} />
      </div>
      {!isSentiment ? (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <div>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>Target</div>
            <div style={{ fontSize: 16, fontWeight: 500 }}>₹{fmt(data.target_price)}</div>
          </div>
          <div>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>Change</div>
            <div style={{ fontSize: 16, fontWeight: 500, color: data.change_pct >= 0 ? "#16a34a" : "#dc2626" }}>
              {fmtPct(data.change_pct)}
            </div>
          </div>
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <div>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>Sentiment Score</div>
            <div style={{ fontSize: 16, fontWeight: 500 }}>{data.sentiment_score}/100</div>
          </div>
          <div>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>Articles</div>
            <div style={{ fontSize: 16, fontWeight: 500 }}>{data.articles_analyzed}</div>
          </div>
          <div style={{ gridColumn: "1/-1" }}>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)", marginBottom: 4 }}>Fear & Greed</div>
            <FearGreedBar score={data.fear_greed_index?.score} label={data.fear_greed_index?.label} />
          </div>
        </div>
      )}
    </div>
  );
}

function FearGreedBar({ score = 50, label = "Neutral" }) {
  const color = score >= 70 ? "#16a34a" : score >= 55 ? "#84cc16" : score >= 45 ? "#d97706" : score >= 30 ? "#f97316" : "#dc2626";
  return (
    <div>
      <div style={{ height: 8, background: "linear-gradient(to right, #dc2626, #f97316, #d97706, #84cc16, #16a34a)", borderRadius: 4, position: "relative", marginBottom: 4 }}>
        <div style={{ position: "absolute", top: -3, left: `${score}%`, transform: "translateX(-50%)", width: 14, height: 14, borderRadius: "50%", background: color, border: "2px solid white" }} />
      </div>
      <div style={{ fontSize: 11, color, fontWeight: 500 }}>{label} ({score})</div>
    </div>
  );
}

function TechnicalsPanel({ data }) {
  if (!data) return null;
  const { momentum, volatility, volume, trend, support_resistance: sr, summary } = data;

  const indicators = [
    { label: "RSI (14)", value: fmt(momentum?.rsi_14, 1), signal: momentum?.rsi_14 > 70 ? "SELL" : momentum?.rsi_14 < 30 ? "BUY" : "HOLD" },
    { label: "MACD Cross", value: momentum?.macd_cross, signal: momentum?.macd_cross === "Bullish" ? "BUY" : "SELL" },
    { label: "Stoch %K", value: fmt(momentum?.stoch_k, 1), signal: momentum?.stoch_k > 80 ? "SELL" : momentum?.stoch_k < 20 ? "BUY" : "HOLD" },
    { label: "BB %", value: fmt(volatility?.bb_percent, 1), signal: volatility?.bb_percent > 80 ? "SELL" : volatility?.bb_percent < 20 ? "BUY" : "HOLD" },
    { label: "ADX (14)", value: fmt(trend?.adx_14, 1), signal: trend?.adx_direction === "Bullish" ? "BUY" : "SELL" },
    { label: "Volume Ratio", value: fmt(volume?.volume_ratio, 2), signal: volume?.volume_ratio > 1.5 ? "BUY" : "HOLD" },
    { label: "OBV Trend", value: volume?.obv_trend, signal: volume?.obv_trend === "Rising" ? "BUY" : "SELL" },
    { label: "CCI (20)", value: fmt(momentum?.cci_20, 1), signal: momentum?.cci_20 > 100 ? "SELL" : momentum?.cci_20 < -100 ? "BUY" : "HOLD" },
  ];

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
        <h3 style={{ margin: 0, fontSize: 16 }}>Technical Analysis</h3>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>Overall:</span>
          <SignalBadge signal={summary?.overall} size="sm" />
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 8, marginBottom: 20 }}>
        {indicators.map(ind => (
          <div key={ind.label} style={{ background: "var(--color-background-secondary)", borderRadius: 8, padding: "10px 12px" }}>
            <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>{ind.label}</div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 4 }}>
              <span style={{ fontSize: 14, fontWeight: 500 }}>{ind.value}</span>
              <SignalBadge signal={ind.signal} />
            </div>
          </div>
        ))}
      </div>

      {sr && (
        <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "14px 16px" }}>
          <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 10 }}>Support & Resistance</div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, fontSize: 13 }}>
            {[
              { l: "R2", v: sr.resistance_2, c: "#dc2626" },
              { l: "R1", v: sr.resistance_1, c: "#f97316" },
              { l: "Pivot", v: sr.pivot, c: "#6b7280" },
              { l: "S1", v: sr.support_1, c: "#84cc16" },
              { l: "S2", v: sr.support_2, c: "#16a34a" },
              { l: "52W Range", v: `${sr.position_52w}%`, c: "#6366f1" },
            ].map(({ l, v, c }) => (
              <div key={l}>
                <div style={{ color: "var(--color-text-secondary)", fontSize: 11 }}>{l}</div>
                <div style={{ color: c, fontWeight: 500 }}>₹{fmt(v)}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: "var(--color-background-primary)", border: "0.5px solid var(--color-border-secondary)", borderRadius: 8, padding: "10px 14px", fontSize: 13 }}>
      <div style={{ color: "var(--color-text-secondary)", marginBottom: 4 }}>{label}</div>
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || "var(--color-text-primary)" }}>
          {p.name}: ₹{fmt(p.value)}
        </div>
      ))}
    </div>
  );
}

// ── Main App ───────────────────────────────────────────────────────────────

export default function BharatPredict() {
  const [activeTab,    setActiveTab]    = useState("predict");
  const [symbol,       setSymbol]       = useState("RELIANCE");
  const [exchange,     setExchange]     = useState("NSE");
  const [horizon,      setHorizon]      = useState("1m");
  const [loading,      setLoading]      = useState(false);
  const [result,       setResult]       = useState(null);
  const [error,        setError]        = useState(null);
  const [searchQuery,  setSearchQuery]  = useState("");
  const [searchResults,setSearchResults]= useState([]);
  const [demoMode,     setDemoMode]     = useState(false);
  const [activeChart,  setActiveChart]  = useState("price");
  const searchRef = useRef(null);

  const runPrediction = useCallback(async (sym = symbol, exch = exchange, hor = horizon) => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const [predRes, histRes] = await Promise.all([
        fetch(`${API_BASE}/predict/${sym}?exchange=${exch}&horizon=${hor}&models=lstm,arima,ml,sentiment`),
        fetch(`${API_BASE}/historical/${sym}?exchange=${exch}&period=1y&interval=1d`),
      ]);

      if (!predRes.ok) throw new Error(`API error ${predRes.status}`);
      const pred = await predRes.json();
      const hist = await histRes.json();

      setResult({ ...pred, historical: hist.data, demo: false });
      setDemoMode(false);
    } catch (err) {
      // Fallback to demo mode
      const mock = generateMockData(sym);
      setResult(mock);
      setDemoMode(true);
      setError(null);
    } finally {
      setLoading(false);
    }
  }, [symbol, exchange, horizon]);

  useEffect(() => {
    runPrediction("RELIANCE", "NSE", "1m");
  }, []);

  const handleSearch = async (q) => {
    setSearchQuery(q);
    if (!q) { setSearchResults([]); return; }
    try {
      const r = await fetch(`${API_BASE}/search?q=${encodeURIComponent(q)}&exchange=${exchange}`);
      if (!r.ok) throw new Error();
      const data = await r.json();
      setSearchResults(data.slice(0, 12));
    } catch {
      // Fallback: filter popular stocks locally when backend is offline
      const filtered = POPULAR_STOCKS.filter(s =>
        s.symbol.includes(q.toUpperCase()) || s.name.toLowerCase().includes(q.toLowerCase())
      );
      setSearchResults(filtered.slice(0, 8));
    }
  };

  const selectStock = (s) => {
    setSymbol(s.symbol);
    setSearchQuery("");
    setSearchResults([]);
    runPrediction(s.symbol, exchange, horizon);
  };

  // Called by Predict button and Enter key
  const handlePredict = async () => {
    const q = searchQuery.trim().toUpperCase();
    if (!q) {
      // Nothing typed — run with currently selected symbol
      runPrediction(symbol, exchange, horizon);
      return;
    }
    // If the typed text exactly matches a search result already shown, use it
    if (searchResults.length > 0) {
      const exact = searchResults.find(s => s.symbol === q) || searchResults[0];
      selectStock(exact);
      return;
    }
    // Otherwise ask the backend for the best match
    try {
      const r = await fetch(`${API_BASE}/search?q=${encodeURIComponent(q)}&exchange=${exchange}`);
      const data = r.ok ? await r.json() : [];
      if (data.length > 0) {
        selectStock(data[0]);
      } else {
        // Treat the typed text as a raw symbol and try anyway
        setSymbol(q);
        setSearchQuery("");
        setSearchResults([]);
        runPrediction(q, exchange, horizon);
      }
    } catch {
      setSymbol(q);
      setSearchQuery("");
      setSearchResults([]);
      runPrediction(q, exchange, horizon);
    }
  };

  // Chart data: merge historical + forecast
  const chartData = (() => {
    if (!result) return [];
    const hist = (result.historical || []).slice(-120).map(d => ({ ...d, type: "historical" }));
    const fc   = (result.ensemble?.forecast || []).map(d => ({ date: d.date, forecast: d.price, type: "forecast" }));
    const lastHist = hist[hist.length - 1];
    const bridge   = lastHist ? [{ date: lastHist.date, close: lastHist.close, forecast: lastHist.close }] : [];
    return [...hist, ...bridge, ...fc];
  })();

  const volumeData = (result?.historical || []).slice(-60).map(d => ({
    date: d.date.slice(5),
    volume: d.volume,
    color: d.close >= d.open ? "#16a34a" : "#dc2626",
  }));

  const modelComparisonData = (() => {
    if (!result?.predictions) return [];
    return Object.entries(result.predictions)
      .filter(([k]) => k !== "sentiment")
      .map(([k, v]) => ({ model: k.toUpperCase(), target: v.target_price, change: v.change_pct }))
      .concat([{ model: "ENSEMBLE", target: result.ensemble?.target_price, change: result.ensemble?.change_pct }]);
  })();

  const ens = result?.ensemble;
  const currPrice = result?.current_price;

  return (
    <div style={{ fontFamily: "var(--font-sans)", color: "var(--color-text-primary)", maxWidth: 1200, margin: "0 auto", padding: "0 0 40px" }}>
      <h2 className="sr-only">BharatPredict — Indian Stock Market Prediction Dashboard</h2>

      {/* ── Header ── */}
      <div style={{ background: "linear-gradient(135deg, #1e3a5f 0%, #0f2744 100%)", borderRadius: "0 0 16px 16px", padding: "20px 24px", marginBottom: 20, color: "white" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
          <div>
            <div style={{ fontSize: 22, fontWeight: 500, letterSpacing: "-0.02em" }}>
              🇮🇳 BharatPredict
            </div>
            <div style={{ fontSize: 13, opacity: 0.7, marginTop: 2 }}>AI-Powered Indian Stock Market Prediction</div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            {demoMode && (
              <span style={{ background: "#d97706", color: "white", fontSize: 11, padding: "3px 10px", borderRadius: 6 }}>
                Demo Mode
              </span>
            )}
            <select value={exchange} onChange={e => setExchange(e.target.value)}
              style={{ background: "rgba(255,255,255,0.15)", color: "white", border: "0.5px solid rgba(255,255,255,0.3)", borderRadius: 8, padding: "6px 10px", fontSize: 13 }}>
              <option value="NSE">NSE</option>
              <option value="BSE">BSE</option>
            </select>
          </div>
        </div>

        {/* Search bar */}
        <div style={{ position: "relative" }} ref={searchRef}>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              value={searchQuery}
              onChange={e => handleSearch(e.target.value)}
              onKeyDown={e => { if (e.key === "Enter") handlePredict(); }}
              placeholder="Search stock symbol or name… (e.g. TCS, HDFC, Reliance)"
              style={{ flex: 1, padding: "10px 16px", borderRadius: 10, border: "none", fontSize: 15, background: "rgba(255,255,255,0.12)", color: "white", outline: "none" }}
            />
            <select value={horizon} onChange={e => setHorizon(e.target.value)}
              style={{ background: "rgba(255,255,255,0.15)", color: "white", border: "0.5px solid rgba(255,255,255,0.3)", borderRadius: 10, padding: "0 12px", fontSize: 14 }}>
              {HORIZONS.map(h => <option key={h.value} value={h.value} style={{ color: "#000" }}>{h.label}</option>)}
            </select>
            <button onClick={handlePredict} disabled={loading}
              style={{ background: "#3b82f6", color: "white", border: "none", borderRadius: 10, padding: "0 20px", fontSize: 14, fontWeight: 500, cursor: "pointer", opacity: loading ? 0.7 : 1 }}>
              {loading ? "Analysing…" : "Predict"}
            </button>
          </div>
          {searchResults.length > 0 && (
            <div style={{ position: "absolute", top: "100%", left: 0, right: 80, background: "var(--color-background-primary)", borderRadius: 10, border: "0.5px solid var(--color-border-secondary)", zIndex: 100, marginTop: 4, overflow: "hidden" }}>
              {searchResults.map(s => (
                <div key={s.symbol} onClick={() => selectStock(s)}
                  style={{ padding: "10px 16px", cursor: "pointer", display: "flex", justifyContent: "space-between", fontSize: 14, color: "var(--color-text-primary)", borderBottom: "0.5px solid var(--color-border-tertiary)" }}
                  onMouseEnter={e => e.currentTarget.style.background = "var(--color-background-secondary)"}
                  onMouseLeave={e => e.currentTarget.style.background = "transparent"}>
                  <span><strong>{s.symbol}</strong> · {s.name}</span>
                  <span style={{ color: "var(--color-text-secondary)", fontSize: 12 }}>{s.sector}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Popular quick-access chips */}
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 12 }}>
          {POPULAR_STOCKS.slice(0, 10).map(s => (
            <button key={s.symbol} onClick={() => selectStock(s)}
              style={{ background: symbol === s.symbol ? "rgba(59,130,246,0.5)" : "rgba(255,255,255,0.1)", color: "white", border: `0.5px solid ${symbol === s.symbol ? "#3b82f6" : "rgba(255,255,255,0.2)"}`, borderRadius: 6, padding: "4px 10px", fontSize: 12, cursor: "pointer" }}>
              {s.symbol}
            </button>
          ))}
        </div>
      </div>

      {loading && (
        <div style={{ textAlign: "center", padding: "60px 20px", color: "var(--color-text-secondary)" }}>
          <div style={{ fontSize: 32, marginBottom: 12 }}>⚡</div>
          <div style={{ fontSize: 16 }}>Running AI models — LSTM, ARIMA, Random Forest, XGBoost & Sentiment...</div>
          <div style={{ fontSize: 13, marginTop: 8, opacity: 0.6 }}>This may take a few seconds on first run</div>
        </div>
      )}

      {result && !loading && (
        <div style={{ padding: "0 4px" }}>
          {/* ── Stock Header ── */}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 16, flexWrap: "wrap", gap: 12 }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <h2 style={{ margin: 0, fontSize: 24 }}>{result.symbol}</h2>
                <span style={{ fontSize: 13, color: "var(--color-text-secondary)", background: "var(--color-background-secondary)", padding: "3px 8px", borderRadius: 6 }}>{result.exchange}</span>
                {ens && <SignalBadge signal={ens.signal} size="lg" />}
              </div>
              <div style={{ fontSize: 14, color: "var(--color-text-secondary)", marginTop: 4 }}>
                {result.meta?.name} · {result.meta?.sector} · {result.meta?.market_cap > 0 ? fmtCr(result.meta.market_cap) : ""}
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <div style={{ fontSize: 32, fontWeight: 500 }}>₹{fmt(currPrice)}</div>
              {ens && (
                <div style={{ fontSize: 14, color: ens.change_pct >= 0 ? "#16a34a" : "#dc2626" }}>
                  {fmtPct(ens.change_pct)} in {HORIZONS.find(h => h.value === horizon)?.label}
                </div>
              )}
            </div>
          </div>

          {/* ── Ensemble Summary Cards ── */}
          {ens && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 10, marginBottom: 20 }}>
              <MetricCard label="Target Price" value={`₹${fmt(ens.target_price)}`} color={ens.change_pct >= 0 ? "#16a34a" : "#dc2626"} />
              <MetricCard label="Expected Return" value={fmtPct(ens.change_pct)} color={ens.change_pct >= 0 ? "#16a34a" : "#dc2626"} />
              <MetricCard label="Model Agreement" value={`${ens.agreement_pct}%`} sub={ens.conviction + " conviction"} />
              <MetricCard label="Risk Level" value={ens.risk_level} />
              <MetricCard label="95% CI Low" value={`₹${fmt(ens.confidence_lo)}`} small />
              <MetricCard label="95% CI High" value={`₹${fmt(ens.confidence_hi)}`} small />
            </div>
          )}

          {/* ── Nav Tabs ── */}
          <div style={{ display: "flex", gap: 2, borderBottom: "0.5px solid var(--color-border-tertiary)", marginBottom: 20 }}>
            {[["predict","🔮 Predictions"], ["chart","📈 Charts"], ["technicals","🔧 Technicals"], ["models","⚗️ Models"]].map(([t, l]) => (
              <button key={t} onClick={() => setActiveTab(t)}
                style={{ padding: "10px 18px", background: "none", border: "none", borderBottom: activeTab === t ? "2px solid #3b82f6" : "2px solid transparent", color: activeTab === t ? "#3b82f6" : "var(--color-text-secondary)", fontSize: 14, cursor: "pointer", fontWeight: activeTab === t ? 500 : 400 }}>
                {l}
              </button>
            ))}
          </div>

          {/* ── Tab: Predictions ── */}
          {activeTab === "predict" && (
            <div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 12, marginBottom: 24 }}>
                {Object.entries(result.predictions || {}).map(([k, v]) => (
                  <ModelCard key={k} modelKey={k} data={v} />
                ))}
              </div>

              {/* Ensemble forecast chart */}
              {ens?.forecast?.length > 0 && (
                <div>
                  <div style={{ fontSize: 15, fontWeight: 500, marginBottom: 12 }}>Ensemble Forecast — {HORIZONS.find(h => h.value === horizon)?.label}</div>
                  <ResponsiveContainer width="100%" height={260}>
                    <AreaChart data={[
                      { date: result.historical?.slice(-1)[0]?.date, price: currPrice },
                      ...ens.forecast.map(d => ({ date: d.date.slice(5), price: d.price }))
                    ]}>
                      <defs>
                        <linearGradient id="fcGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%"  stopColor="#3b82f6" stopOpacity={0.15} />
                          <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                      <XAxis dataKey="date" tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} />
                      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} tickFormatter={v => `₹${fmt(v, 0)}`} width={72} />
                      <Tooltip content={<CustomTooltip />} />
                      <Area type="monotone" dataKey="price" stroke="#3b82f6" fill="url(#fcGrad)" strokeWidth={2} dot={false} name="Forecast" />
                      <ReferenceLine y={ens.confidence_hi} stroke="#16a34a" strokeDasharray="4 4" strokeOpacity={0.5} label={{ value: "High", fill: "#16a34a", fontSize: 10 }} />
                      <ReferenceLine y={ens.confidence_lo} stroke="#dc2626" strokeDasharray="4 4" strokeOpacity={0.5} label={{ value: "Low", fill: "#dc2626", fontSize: 10 }} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}

              {/* Sentiment articles */}
              {result.predictions?.sentiment?.top_articles?.length > 0 && (
                <div style={{ marginTop: 20 }}>
                  <div style={{ fontSize: 15, fontWeight: 500, marginBottom: 10 }}>Recent News Sentiment</div>
                  {result.predictions.sentiment.top_articles.slice(0, 4).map((a, i) => (
                    <div key={i} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "10px 0", borderBottom: "0.5px solid var(--color-border-tertiary)" }}>
                      <div>
                        <div style={{ fontSize: 13 }}>{a.title}</div>
                        <div style={{ fontSize: 11, color: "var(--color-text-secondary)", marginTop: 2 }}>{a.source} · {a.date}</div>
                      </div>
                      <SignalBadge signal={a.label} />
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* ── Tab: Charts ── */}
          {activeTab === "chart" && (
            <div>
              <div style={{ display: "flex", gap: 6, marginBottom: 16 }}>
                {[["price","Price & Forecast"], ["volume","Volume"], ["comparison","Model Comparison"]].map(([k, l]) => (
                  <button key={k} onClick={() => setActiveChart(k)}
                    style={{ padding: "6px 14px", borderRadius: 8, border: `0.5px solid ${activeChart === k ? "#3b82f6" : "var(--color-border-tertiary)"}`, background: activeChart === k ? "#3b82f620" : "none", color: activeChart === k ? "#3b82f6" : "var(--color-text-secondary)", fontSize: 13, cursor: "pointer" }}>
                    {l}
                  </button>
                ))}
              </div>

              {activeChart === "price" && (
                <div>
                  <ResponsiveContainer width="100%" height={320}>
                    <ComposedChart data={chartData}>
                      <defs>
                        <linearGradient id="histGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%"  stopColor="#6366f1" stopOpacity={0.12} />
                          <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                      <XAxis dataKey="date" tick={{ fontSize: 10, fill: "var(--color-text-secondary)" }} tickFormatter={d => d?.slice(5) ?? ""} />
                      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} tickFormatter={v => `₹${fmt(v, 0)}`} width={72} />
                      <Tooltip content={<CustomTooltip />} />
                      <Legend />
                      <Area type="monotone" dataKey="close"    stroke="#6366f1" fill="url(#histGrad)" strokeWidth={1.5} dot={false} name="Historical" connectNulls />
                      <Line  type="monotone" dataKey="forecast" stroke="#f59e0b" strokeWidth={2} dot={false} strokeDasharray="6 3" name="Ensemble Forecast" connectNulls />
                    </ComposedChart>
                  </ResponsiveContainer>

                  {/* MA lines */}
                  <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 12, fontSize: 13, color: "var(--color-text-secondary)" }}>
                    {result.technicals?.moving_averages && Object.entries(result.technicals.moving_averages)
                      .filter(([k]) => k.startsWith("sma") || k.startsWith("ema"))
                      .map(([k, v]) => (
                        <span key={k}>{k.toUpperCase()}: <strong style={{ color: "var(--color-text-primary)" }}>₹{fmt(v)}</strong></span>
                      ))}
                  </div>
                </div>
              )}

              {activeChart === "volume" && (
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={volumeData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                    <XAxis dataKey="date" tick={{ fontSize: 10, fill: "var(--color-text-secondary)" }} />
                    <YAxis tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} tickFormatter={v => `${(v / 1e6).toFixed(1)}M`} width={50} />
                    <Tooltip formatter={(v) => [`${(v / 1e6).toFixed(2)}M`, "Volume"]} />
                    <Bar dataKey="volume" fill="#6366f1" opacity={0.7} radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}

              {activeChart === "comparison" && modelComparisonData.length > 0 && (
                <div>
                  <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={modelComparisonData} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                      <XAxis type="number" domain={["auto", "auto"]} tick={{ fontSize: 11 }} tickFormatter={v => `₹${fmt(v, 0)}`} />
                      <YAxis type="category" dataKey="model" tick={{ fontSize: 12 }} width={80} />
                      <Tooltip formatter={(v) => [`₹${fmt(v)}`, "Target Price"]} />
                      <Bar dataKey="target" fill="#6366f1" radius={[0, 4, 4, 0]}>
                        {modelComparisonData.map((entry, i) => (
                          <rect key={i} fill={Object.values(MODEL_COLORS)[i] || "#6366f1"} />
                        ))}
                      </Bar>
                      <ReferenceLine x={currPrice} stroke="#dc2626" strokeDasharray="4 4" label={{ value: "Current", fill: "#dc2626", fontSize: 11 }} />
                    </BarChart>
                  </ResponsiveContainer>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 8, marginTop: 12 }}>
                    {modelComparisonData.map(m => (
                      <div key={m.model} style={{ background: "var(--color-background-secondary)", borderRadius: 8, padding: "10px 12px" }}>
                        <div style={{ fontSize: 12, color: "var(--color-text-secondary)" }}>{m.model}</div>
                        <div style={{ fontSize: 16, fontWeight: 500 }}>₹{fmt(m.target)}</div>
                        <div style={{ fontSize: 13, color: m.change >= 0 ? "#16a34a" : "#dc2626" }}>{fmtPct(m.change)}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ── Tab: Technicals ── */}
          {activeTab === "technicals" && <TechnicalsPanel data={result.technicals} />}

          {/* ── Tab: Models ── */}
          {activeTab === "models" && (
            <div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                {[
                  { key: "lstm",      title: "LSTM Deep Learning",           desc: "Bidirectional LSTM with 2 layers, dropout regularisation and multi-feature input (OHLCV + derived indicators). Best for short-to-medium term patterns.", color: MODEL_COLORS.lstm },
                  { key: "arima",     title: "ARIMA / SARIMA",               desc: "Auto-selected order (p,d,q) via AIC minimisation. Handles trend and seasonality. Provides statistical confidence intervals. Best for stationary trends.", color: MODEL_COLORS.arima },
                  { key: "ml",        title: "Random Forest + XGBoost",      desc: "50+ engineered features: MA, RSI, MACD, Bollinger Bands, OBV, ATR, Stochastic, CCI. Recursive multi-step forecast. Best for feature-rich prediction.", color: MODEL_COLORS.ml },
                  { key: "sentiment", title: "News & Social Sentiment",      desc: "Analyses Indian financial news (ET, Moneycontrol, Mint) with VADER NLP + keyword scoring. Generates Fear & Greed index. Best for event-driven moves.", color: MODEL_COLORS.sentiment },
                ].map(m => (
                  <div key={m.key} style={{ background: "var(--color-background-primary)", border: "0.5px solid var(--color-border-tertiary)", borderRadius: 12, padding: "16px", borderLeft: `4px solid ${m.color}` }}>
                    <div style={{ fontWeight: 500, fontSize: 15, marginBottom: 8 }}>{m.title}</div>
                    <div style={{ fontSize: 13, color: "var(--color-text-secondary)", lineHeight: 1.6 }}>{m.desc}</div>
                    {result.predictions?.[m.key] && (
                      <div style={{ marginTop: 12, paddingTop: 12, borderTop: "0.5px solid var(--color-border-tertiary)", display: "flex", justifyContent: "space-between" }}>
                        <div>
                          <div style={{ fontSize: 11, color: "var(--color-text-secondary)" }}>Variant</div>
                          <div style={{ fontSize: 13 }}>{result.predictions[m.key].model_variant || "—"}</div>
                        </div>
                        <SignalBadge signal={result.predictions[m.key].signal || result.predictions[m.key].overall} />
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {ens?.weights_used && (
                <div style={{ marginTop: 20, background: "var(--color-background-secondary)", borderRadius: 12, padding: 16 }}>
                  <div style={{ fontSize: 15, fontWeight: 500, marginBottom: 12 }}>Ensemble Weights — {HORIZONS.find(h => h.value === horizon)?.label} horizon</div>
                  <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
                    {Object.entries(ens.weights_used).map(([k, w]) => (
                      <div key={k} style={{ flex: 1, minWidth: 120 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 4 }}>
                          <span>{k.toUpperCase()}</span>
                          <span style={{ fontWeight: 500 }}>{Math.round(w * 100)}%</span>
                        </div>
                        <div style={{ height: 6, background: "var(--color-border-tertiary)", borderRadius: 3 }}>
                          <div style={{ height: "100%", width: `${w * 100}%`, background: MODEL_COLORS[k] || "#6b7280", borderRadius: 3 }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {demoMode && (
            <div style={{ marginTop: 24, padding: "12px 16px", background: "#d97706" + "15", border: "0.5px solid #d97706" + "40", borderRadius: 8, fontSize: 13, color: "#92400e" }}>
              <strong>Demo Mode:</strong> Backend not detected. Start the Flask server with <code>python app.py</code> in the <code>backend/</code> folder to use live NSE/BSE data and real AI models.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
