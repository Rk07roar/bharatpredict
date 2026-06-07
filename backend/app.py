"""
BharatPredict - Indian Stock Market Prediction Engine
Main Flask API Server
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import traceback

app = Flask(__name__)
CORS(app)

from data.fetcher import StockDataFetcher
from data.stock_loader import get_stock_list
from models.ensemble import EnsemblePredictor
from models.lstm_model import LSTMPredictor
from models.arima_model import ARIMAPredictor
from models.ml_model import MLPredictor
from models.sentiment import SentimentAnalyzer
from utils.technical import TechnicalAnalysis

fetcher = StockDataFetcher()
sentiment = SentimentAnalyzer()

# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "engine": "BharatPredict v1.0"})


@app.route("/api/search", methods=["GET"])
def search_stocks_route():
    """Search NSE/BSE stocks by name or symbol (full universe)"""
    query = request.args.get("q", "").upper()
    exchange = request.args.get("exchange", "NSE")
    results = fetcher.search(query, exchange)
    return jsonify(results)


@app.route("/api/stocks", methods=["GET"])
def list_all_stocks():
    """
    Return the complete listed-stock universe for an exchange.
    ?exchange=NSE|BSE   (default NSE)
    ?page=1&per_page=100  for pagination
    """
    exchange = request.args.get("exchange", "NSE").upper()
    page     = int(request.args.get("page",     1))
    per_page = min(int(request.args.get("per_page", 100)), 500)

    stocks = get_stock_list(exchange)
    total  = len(stocks)
    start  = (page - 1) * per_page
    end    = start + per_page

    return jsonify({
        "exchange":  exchange,
        "total":     total,
        "page":      page,
        "per_page":  per_page,
        "pages":     (total + per_page - 1) // per_page,
        "stocks":    stocks[start:end],
    })


@app.route("/api/stocks/refresh", methods=["POST"])
def refresh_stock_lists():
    """Force re-download of NSE & BSE stock lists from source."""
    from data import stock_loader
    stock_loader._cache.clear()
    nse = stock_loader.load_nse()
    bse = stock_loader.load_bse()
    stock_loader._cache["NSE"] = nse
    stock_loader._cache["BSE"] = bse
    return jsonify({
        "status": "refreshed",
        "nse_count": len(nse),
        "bse_count": len(bse),
    })


@app.route("/api/quote/<symbol>", methods=["GET"])
def get_quote(symbol):
    """Get real-time quote for a stock"""
    exchange = request.args.get("exchange", "NSE")
    try:
        quote = fetcher.get_quote(symbol, exchange)
        return jsonify(quote)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/historical/<symbol>", methods=["GET"])
def get_historical(symbol):
    """Get historical OHLCV data"""
    exchange = request.args.get("exchange", "NSE")
    period = request.args.get("period", "1y")   # 1m, 3m, 6m, 1y, 2y, 5y
    interval = request.args.get("interval", "1d")
    try:
        data = fetcher.get_historical(symbol, exchange, period, interval)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/predict/<symbol>", methods=["GET"])
def predict(symbol):
    """
    Run full ensemble prediction.
    horizon: 1d | 1w | 1m | 3m | 6m | 1y
    models:  lstm,arima,ml,sentiment (comma-separated, default all)
    """
    exchange  = request.args.get("exchange", "NSE")
    horizon   = request.args.get("horizon", "1w")
    model_list = request.args.get("models", "lstm,arima,ml,sentiment").split(",")

    try:
        # 1. Fetch data
        hist = fetcher.get_historical(symbol, exchange, period="2y", interval="1d")
        if not hist or not hist.get("data"):
            return jsonify({"error": "Insufficient historical data"}), 400

        results = {}

        # 2. Run requested models
        if "lstm" in model_list:
            lstm = LSTMPredictor()
            results["lstm"] = lstm.predict(hist["data"], horizon)

        if "arima" in model_list:
            arima = ARIMAPredictor()
            results["arima"] = arima.predict(hist["data"], horizon)

        if "ml" in model_list:
            ml = MLPredictor()
            results["ml"] = ml.predict(hist["data"], horizon)

        if "sentiment" in model_list:
            sent = sentiment.analyze(symbol)
            results["sentiment"] = sent

        # 3. Ensemble
        ensemble = EnsemblePredictor()
        final = ensemble.combine(results, horizon)

        # 4. Technical indicators
        ta = TechnicalAnalysis(hist["data"])
        indicators = ta.get_all()

        return jsonify({
            "symbol":      symbol,
            "exchange":    exchange,
            "horizon":     horizon,
            "current_price": hist["data"][-1]["close"],
            "predictions": results,
            "ensemble":    final,
            "technicals":  indicators,
            "meta":        hist["meta"]
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/technicals/<symbol>", methods=["GET"])
def get_technicals(symbol):
    """Get technical analysis indicators"""
    exchange = request.args.get("exchange", "NSE")
    try:
        hist = fetcher.get_historical(symbol, exchange, period="1y", interval="1d")
        ta   = TechnicalAnalysis(hist["data"])
        return jsonify({"symbol": symbol, "indicators": ta.get_all()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/sentiment/<symbol>", methods=["GET"])
def get_sentiment(symbol):
    """Get news sentiment for a symbol"""
    try:
        result = sentiment.analyze(symbol)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/compare", methods=["GET"])
def compare_stocks():
    """Compare multiple stocks"""
    symbols  = request.args.get("symbols", "").split(",")
    exchange = request.args.get("exchange", "NSE")
    period   = request.args.get("period", "1y")
    if not symbols or symbols == [""]:
        return jsonify({"error": "Provide symbols param"}), 400

    out = {}
    for sym in symbols[:5]:  # cap at 5
        try:
            hist = fetcher.get_historical(sym.strip(), exchange, period, "1d")
            out[sym] = hist
        except Exception:
            out[sym] = {"error": "Not found"}
    return jsonify(out)


if __name__ == "__main__":
    print("🚀  BharatPredict API starting on http://localhost:5000")
    app.run(debug=True, port=5000)
