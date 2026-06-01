#!/bin/bash
# BharatPredict - Quick Start Script

echo "🇮🇳  BharatPredict - Indian Stock Market Prediction Engine"
echo "=========================================================="

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌  Python 3 not found. Install Python 3.10+"
    exit 1
fi

# Check Node
if ! command -v node &> /dev/null; then
    echo "❌  Node.js not found. Install Node.js 18+"
    exit 1
fi

echo ""
echo "📦  Installing Python dependencies..."
cd backend
pip install -r requirements.txt -q

echo ""
echo "📦  Installing frontend dependencies..."
cd ../frontend
npm install -q

echo ""
echo "🚀  Starting BharatPredict..."
echo "   Backend  → http://localhost:5000"
echo "   Frontend → http://localhost:5173"
echo ""

# Start backend in background
cd ../backend
python app.py &
BACKEND_PID=$!

# Start frontend
cd ../frontend
npm run dev &
FRONTEND_PID=$!

echo "✅  Both services started."
echo "   Backend  PID: $BACKEND_PID"
echo "   Frontend PID: $FRONTEND_PID"
echo ""
echo "Press Ctrl+C to stop both services."

# Wait and cleanup
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'Stopped.'" EXIT
wait
