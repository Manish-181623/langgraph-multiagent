# Multi-Agent RAG System

A comprehensive multi-agent system combining RAG (Retrieval-Augmented Generation), Calculator, and Web Search capabilities.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the Backend
```bash
python backend/main.py
```
Backend runs on `http://localhost:8000`

### 3. Start the Frontend
```bash
streamlit run frontend/streamlit_app.py
```
Frontend opens in your browser at `http://localhost:8501`

## ✨ Features

### 📚 RAG Agent
- Upload and manage documents (text, PDF, markdown)
- Semantic search with ChromaDB vector database
- Context-aware answers with source citations
- Document chunking and embedding

### 🔢 Calculator Agent
- Basic arithmetic operations
- Advanced math functions (sqrt, pow, trig)
- Safe expression evaluation
- Equation solving

### 🌐 Web Search Agent
- Real-time web search capabilities
- Latest news and information
- Fact verification
- Current event tracking

### 🤖 Auto Mode
- Intelligent query routing
- Automatic agent selection
- Multi-agent coordination

## 🏗️ Architecture

### Backend (`/backend`)
- **FastAPI** REST API
- **Endpoints**:
  - `POST /upload` - Upload documents
  - `POST /query` - Query documents (RAG)
  - `POST /calculate` - Perform calculations
  - `POST /search` - Web search
  - `GET /documents` - List all documents
  - `DELETE /documents/{doc_id}` - Delete a document
  - `GET /health` - Health check

### RAG System (`/rag_system`)
- **ChromaDB** vector database
- **HuggingFace Embeddings** (all-MiniLM-L6-v2)
- Document chunking with overlap
- Semantic search and retrieval

### Agents (`/agents`)
- **RAG Agent** - Document retrieval and Q&A
- **Calculator Agent** - Mathematical computations
- **Web Search Agent** - Internet search
- **Supervisor** - Agent coordination

### Frontend (`/frontend`)
- **Streamlit** web interface
- Multi-agent mode selection
- Document upload UI
- Chat interface with agent routing
- Dashboard with system statistics

## 📝 Usage

### RAG Mode
1. Upload documents using the sidebar
2. Ask questions about your documents
3. View answers with source citations

### Calculator Mode
1. Switch to Calculator mode
2. Enter mathematical expressions
3. Get instant results

### Web Search Mode
1. Switch to Web Search mode
2. Enter search queries
3. Get current information

### Auto Mode
1. Switch to Auto mode
2. Ask any question
3. System routes to the best agent


## 📊 Technical Details

- **Vector Store**: ChromaDB (persistent)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Chunk Size**: 500 characters
- **Chunk Overlap**: 50 characters
- **Storage**: `/data/chroma_db/` and `/data/documents.json`

## 🔧 Configuration

The system uses environment variables from `.env`:
- `GOOGLE_API_KEY` - For LLM-based answer generation (optional)

If no API key is provided, the system will return context directly without LLM processing.

## 📦 Dependencies

Main dependencies:
- `fastapi` - Backend API
- `streamlit` - Frontend UI
- `chromadb` - Vector database
- `sentence-transformers` - Embeddings
- `langchain` - Text processing and agents
- `PyPDF2` - PDF handling
- `duckduckgo-search` - Web search

See `requirements.txt` for full list.

## 🎯 API Examples

### Upload a Document
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.txt" \
  -F "title=My Document"
```

### Query Documents
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?", "top_k": 3}'
```

### Calculate
```bash
curl -X POST "http://localhost:8000/calculate" \
  -H "Content-Type: application/json" \
  -d '{"expression": "25 * 4 + 10"}'
```

### Web Search
```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "latest AI news"}'
```

## 📄 License

This project is part of the LangGraph Multi-Agent system.

---

**Ready to use!** 🚀 Upload documents, perform calculations, and search the web - all in one system!
