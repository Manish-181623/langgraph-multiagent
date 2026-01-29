# Simple RAG System with ChromaDB

This is a simple RAG (Retrieval-Augmented Generation) system with document upload and query capabilities.

## Features
- Upload documents (text files, PDFs)
- Query documents using natural language
- Vector-based semantic search using ChromaDB
- Simple and clean API

## Endpoints
- `POST /upload` - Upload documents
- `POST /query` - Query uploaded documents
- `GET /documents` - List all uploaded documents
- `DELETE /documents/{doc_id}` - Delete a document
