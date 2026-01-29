"""
Hybrid RAG System with Vector + Keyword Search
Implements BM25 keyword search combined with vector semantic search
"""
import os
import json
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import logging
import re

import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
import numpy as np

# Configure logging
# Configure logging
# logging.basicConfig(level=logging.INFO) # Removed in favor of central config
# logger = logging.getLogger(__name__) # Replaced with specific RAG logger
import logging
rag_logger = logging.getLogger("rag_debugger")
logger = logging.getLogger(__name__) # Keep generic logger for errors/initialization if needed, or use rag_logger for everything related to RAG logic

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
DOCUMENTS_FILE = DATA_DIR / "documents.json"
BM25_INDEX_FILE = DATA_DIR / "bm25_index.json"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)


class SemanticChunker:
    """Semantic-aware text chunker that preserves sentence and paragraph boundaries"""
    
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """Split text into semantic chunks preserving boundaries"""
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph exceeds chunk size
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    # Add overlap from end of previous chunk
                    overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                    current_chunk = overlap_text + " " + para
                else:
                    # Paragraph itself is too long, split by sentences
                    sentences = self._split_into_sentences(para)
                    for sent in sentences:
                        if len(current_chunk) + len(sent) > self.chunk_size:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sent
                        else:
                            current_chunk += " " + sent if current_chunk else sent
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]


class HybridRAG:
    """Hybrid RAG system with vector + keyword search"""
    
    def __init__(self):
        """Initialize the Hybrid RAG system"""
        logger.info("Initializing Hybrid RAG system...")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create separate collections for vector and keyword search
        self.vector_collection = self.client.get_or_create_collection(
            name="vector_search",
            metadata={"description": "Vector embeddings for semantic search"}
        )
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize semantic chunker
        self.chunker = SemanticChunker(chunk_size=500, chunk_overlap=50)
        
        # Load documents metadata
        self.documents = self._load_documents()
        
        # Initialize BM25 index
        self.bm25_index = None
        self.bm25_docs = []
        self.bm25_metadata = []
        self._load_bm25_index()
        
        logger.info(f"Hybrid RAG initialized with {len(self.documents)} documents")
    
    def _load_documents(self) -> List[Dict]:
        """Load documents metadata from JSON file"""
        if DOCUMENTS_FILE.exists():
            with open(DOCUMENTS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def _save_documents(self):
        """Save documents metadata to JSON file"""
        with open(DOCUMENTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, indent=2, ensure_ascii=False)
    
    def _load_bm25_index(self):
        """Load BM25 index from file"""
        if BM25_INDEX_FILE.exists():
            try:
                with open(BM25_INDEX_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.bm25_docs = data.get('docs', [])
                    self.bm25_metadata = data.get('metadata', [])
                    
                    if self.bm25_docs:
                        # Tokenize documents for BM25
                        tokenized_docs = [doc.lower().split() for doc in self.bm25_docs]
                        self.bm25_index = BM25Okapi(tokenized_docs)
                        logger.info(f"Loaded BM25 index with {len(self.bm25_docs)} documents")
            except Exception as e:
                logger.error(f"Error loading BM25 index: {e}")
                self.bm25_docs = []
                self.bm25_metadata = []
    
    def _save_bm25_index(self):
        """Save BM25 index to file"""
        try:
            data = {
                'docs': self.bm25_docs,
                'metadata': self.bm25_metadata
            }
            with open(BM25_INDEX_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving BM25 index: {e}")
    
    def add_document(self, title: str, content: str, filename: Optional[str] = None, 
                     doc_type: str = "txt") -> Tuple[bool, str]:
        """
        Add a document to both vector and keyword indices
        
        Args:
            title: Document title
            content: Document content
            filename: Optional filename
            doc_type: Document type (txt, pdf, md, docx)
            
        Returns:
            Tuple of (success, document_id)
        """
        try:
            # Generate document ID
            doc_id = str(uuid.uuid4())
            
            # Split content into semantic chunks
            chunks = self.chunker.split_text(content)
            logger.info(f"Split document '{title}' into {len(chunks)} semantic chunks")
            
            # Generate embeddings for vector search
            chunk_embeddings = self.embeddings.embed_documents(chunks)
            
            # Prepare data for both indices
            chunk_ids = []
            chunk_metadatas = []
            
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{i}"
                chunk_ids.append(chunk_id)
                
                # Add context metadata
                context_before = chunks[i-1][:100] if i > 0 else ""
                context_after = chunks[i+1][:100] if i < len(chunks)-1 else ""
                
                metadata = {
                    "doc_id": doc_id,
                    "title": title,
                    "filename": filename or title,
                    "doc_type": doc_type,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "chunk_type": "semantic",
                    "context_before": context_before,
                    "context_after": context_after
                }
                chunk_metadatas.append(metadata)
                
                # Add to BM25 index
                self.bm25_docs.append(chunk)
                self.bm25_metadata.append(metadata)
            
            # Add to vector collection (ChromaDB)
            self.vector_collection.add(
                ids=chunk_ids,
                embeddings=chunk_embeddings,
                documents=chunks,
                metadatas=chunk_metadatas
            )
            
            # Rebuild BM25 index
            tokenized_docs = [doc.lower().split() for doc in self.bm25_docs]
            self.bm25_index = BM25Okapi(tokenized_docs)
            self._save_bm25_index()
            
            # Save document metadata
            doc_metadata = {
                "id": doc_id,
                "title": title,
                "filename": filename or title,
                "doc_type": doc_type,
                "content_length": len(content),
                "num_chunks": len(chunks),
                "uploaded_at": datetime.now().isoformat()
            }
            self.documents.append(doc_metadata)
            self._save_documents()
            
            logger.info(f"Successfully added document '{title}' with ID: {doc_id}")
            return True, doc_id
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            import traceback
            traceback.print_exc()
            return False, str(e)
    
    def vector_search(self, query_text: str, top_k: int = 5, min_score: float = 0.0) -> List[Dict]:
        """
        Perform vector-based semantic search
        
        Args:
            query_text: Query text
            top_k: Number of results to return
            min_score: Minimum similarity score (0-1) to include a result
        """
        try:
            query_embedding = self.embeddings.embed_query(query_text)
            
            results = self.vector_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            rag_logger.info(f"Vector search raw count: {len(results['documents'][0]) if results['documents'] else 0}")
            
            formatted_results = []
            if results and results['documents'] and len(results['documents']) > 0:
                for i in range(len(results['documents'][0])):
                    # Convert distance to similarity score (0-1)
                    distance = results['distances'][0][i]
                    similarity = 1 / (1 + distance)
                    
                    if similarity >= min_score:
                        formatted_results.append({
                            "content": results['documents'][0][i],
                            "metadata": results['metadatas'][0][i],
                            "score": similarity,
                            "search_type": "vector"
                        })
            
            rag_logger.info(f"Vector search returned {len(formatted_results)} results (min_score={min_score})")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in vector search: {e}")
            return []
    
    def keyword_search(self, query_text: str, top_k: int = 5, min_score: float = 0.0) -> List[Dict]:
        """
        Perform BM25 keyword search
        
        Args:
            query_text: Query text
            top_k: Number of results to return
            min_score: Minimum normalized score (0-1) to include a result
        """
        try:
            if not self.bm25_index or not self.bm25_docs:
                logger.warning("BM25 index is empty")
                return []
            
            # Tokenize query
            tokenized_query = query_text.lower().split()
            
            # Get BM25 scores
            scores = self.bm25_index.get_scores(tokenized_query)
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            rag_logger.info(f"Keyword search raw top_k candidates: {len(top_indices)}")
            
            formatted_results = []
            for idx in top_indices:
                if scores[idx] > 0:  # Only include results with positive scores
                    # Normalize score to 0-1 range
                    max_score = scores[top_indices[0]] if len(top_indices) > 0 else 1
                    normalized_score = scores[idx] / max_score if max_score > 0 else 0
                    
                    if normalized_score >= min_score:
                        formatted_results.append({
                            "content": self.bm25_docs[idx],
                            "metadata": self.bm25_metadata[idx],
                            "score": float(normalized_score),
                            "search_type": "keyword"
                        })
            
            rag_logger.info(f"Keyword search returned {len(formatted_results)} results (min_score={min_score})")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in keyword search: {e}")
            return []
    
    def hybrid_search(self, query_text: str, top_k: int = 5, 
                     vector_weight: float = 0.5, keyword_weight: float = 0.5,
                     min_score: float = 0.0) -> List[Dict]:
        """
        Perform hybrid search using Reciprocal Rank Fusion (RRF)
        
        Args:
            query_text: Query text
            top_k: Number of results to return
            vector_weight: Weight for vector search (0-1)
            keyword_weight: Weight for keyword search (0-1)
            min_score: Minimum score (0-1) for individual search results to be considered
            
        Returns:
            List of results with combined scores
        """
        try:
            # Get results from both searches
            # Pass min_score to underlying searches to filter early
            vector_results = self.vector_search(query_text, top_k=top_k*2, min_score=min_score)
            keyword_results = self.keyword_search(query_text, top_k=top_k*2, min_score=min_score)
            
            # Reciprocal Rank Fusion
            rrf_scores = {}
            k = 60  # RRF constant
            
            # Add vector search scores
            for rank, result in enumerate(vector_results, 1):
                chunk_id = f"{result['metadata']['doc_id']}_chunk_{result['metadata']['chunk_index']}"
                rrf_score = vector_weight / (k + rank)
                rrf_scores[chunk_id] = {
                    'score': rrf_score,
                    'result': result,
                    'vector_rank': rank,
                    'vector_score': result['score']
                }
            
            # Add keyword search scores
            for rank, result in enumerate(keyword_results, 1):
                chunk_id = f"{result['metadata']['doc_id']}_chunk_{result['metadata']['chunk_index']}"
                rrf_score = keyword_weight / (k + rank)
                
                if chunk_id in rrf_scores:
                    rrf_scores[chunk_id]['score'] += rrf_score
                    rrf_scores[chunk_id]['keyword_rank'] = rank
                    rrf_scores[chunk_id]['keyword_score'] = result['score']
                    rrf_scores[chunk_id]['result']['search_type'] = 'hybrid'
                else:
                    rrf_scores[chunk_id] = {
                        'score': rrf_score,
                        'result': result,
                        'keyword_rank': rank,
                        'keyword_score': result['score']
                    }
            
            # Sort by combined score
            sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1]['score'], reverse=True)
            
            # Format results
            formatted_results = []
            for chunk_id, data in sorted_results[:top_k]:
                result = data['result'].copy()
                result['score'] = data['score']
                result['vector_score'] = data.get('vector_score', 0.0)
                result['keyword_score'] = data.get('keyword_score', 0.0)
                result['search_type'] = 'hybrid'
                formatted_results.append(result)
            
            rag_logger.info(f"Hybrid search returned {len(formatted_results)} results")
            for i, res in enumerate(formatted_results[:2]):
                 rag_logger.info(f"  Result {i+1}: Score={res['score']:.4f} (Vec={res['vector_score']:.3f}, Key={res['keyword_score']:.3f}) - {res['metadata'].get('title', 'No Title')}")

            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def query(self, query_text: str, top_k: int = 3, search_mode: str = "hybrid", 
              min_score: float = 0.0) -> List[Dict]:
        """
        Query the system with specified search mode
        
        Args:
            query_text: Query text
            top_k: Number of results
            search_mode: 'vector', 'keyword', or 'hybrid'
            min_score: Minimum similarity/relevance score
        """
        if search_mode == "vector":
            return self.vector_search(query_text, top_k, min_score=min_score)
        elif search_mode == "keyword":
            return self.keyword_search(query_text, top_k, min_score=min_score)
        else:  # hybrid
            return self.hybrid_search(query_text, top_k, min_score=min_score)
    
    def get_context_for_query(self, query_text: str, top_k: int = 3, 
                              search_mode: str = "hybrid", min_score: float = 0.0) -> str:
        """Get formatted context for a query"""
        results = self.query(query_text, top_k, search_mode, min_score=min_score)
        
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            content = result['content']
            score = result.get('score', 0)
            search_type = result.get('search_type', 'unknown')
            
            context_parts.append(
                f"[Document: {metadata['title']}, Chunk {metadata['chunk_index']+1}/{metadata['total_chunks']}, "
                f"Score: {score:.3f}, Type: {search_type}]\n{content}"
            )
        
        return "\n\n".join(context_parts)
    
    def get_documents(self) -> List[Dict]:
        """Get all documents metadata"""
        return self.documents
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from both indices"""
        try:
            # Delete from vector collection
            results = self.vector_collection.get(where={"doc_id": doc_id})
            
            if results and results['ids']:
                self.vector_collection.delete(ids=results['ids'])
            
            # Delete from BM25 index
            indices_to_remove = []
            for i, metadata in enumerate(self.bm25_metadata):
                if metadata.get('doc_id') == doc_id:
                    indices_to_remove.append(i)
            
            # Remove in reverse order to maintain indices
            for i in reversed(indices_to_remove):
                del self.bm25_docs[i]
                del self.bm25_metadata[i]
            
            # Rebuild BM25 index
            if self.bm25_docs:
                tokenized_docs = [doc.lower().split() for doc in self.bm25_docs]
                self.bm25_index = BM25Okapi(tokenized_docs)
            else:
                self.bm25_index = None
            
            self._save_bm25_index()
            
            # Remove from documents list
            self.documents = [doc for doc in self.documents if doc['id'] != doc_id]
            self._save_documents()
            
            logger.info(f"Successfully deleted document {doc_id}")
            return True
                
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False


# Global instance
_rag_instance = None

def get_rag() -> HybridRAG:
    """Get or create RAG instance"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = HybridRAG()
    return _rag_instance
