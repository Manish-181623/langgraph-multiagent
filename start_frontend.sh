#!/bin/bash
# start_frontend.sh

echo "Starting Streamlit Frontend..."

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Start the frontend
echo "Starting Streamlit frontend on http://localhost:8501"
cd frontend
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
