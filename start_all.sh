#!/bin/bash
# Quick start script for the Multi-Agent RAG System

echo "🚀 Starting Multi-Agent RAG System..."
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please create one first:"
    echo "   python3 -m venv .venv"
    echo "   source .venv/bin/activate"
    echo "   pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
source .venv/bin/activate

echo "✅ Virtual environment activated"
echo ""

# Start backend in background
echo "📡 Starting backend server..."
python backend/main.py > backend.log 2>&1 &
BACKEND_PID=$!
echo "   Backend PID: $BACKEND_PID"
echo "   Backend running on http://localhost:8000"
echo ""

# Wait for backend to start
sleep 3

# Start frontend
echo "🎨 Starting Streamlit frontend..."
echo "   Frontend will open in your browser"
echo ""
streamlit run frontend/streamlit_app.py

# Cleanup on exit
echo ""
echo "🛑 Shutting down..."
kill $BACKEND_PID 2>/dev/null
echo "✅ All services stopped"
