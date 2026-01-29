from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import sys
import os
import logging
from pathlib import Path
from datetime import datetime
import uvicorn
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from rag_system.simple_rag import get_rag
from graph.graph_builder import create_graph
from config.logging_config import setup_logging

# Configure logging
loggers = setup_logging()
logger = loggers["system"]
query_logger = loggers["query"]

app = FastAPI(title="Simple RAG System API", version="2.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3
    search_mode: Optional[str] = "hybrid"  # vector, keyword, or hybrid
    llm_provider: Optional[str] = "gemini"
    llm_model: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    answer: str
    context: List[Dict]
    search_mode: Optional[str] = "hybrid"
    timestamp: str

class UploadResponse(BaseModel):
    success: bool
    message: str
    document_id: Optional[str] = None

class DocumentInfo(BaseModel):
    id: str
    title: str
    filename: str
    content_length: int
    num_chunks: int
    uploaded_at: str


@app.get("/")
async def root():
    """Health check endpoint"""
    logger.info("Health check requested")
    return {
        "message": "Simple RAG System API is running",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None)
):
    """
    Upload a document to the RAG system
    
    Args:
        file: File to upload (text, PDF, etc.)
        title: Optional title for the document
    """
    logger.info(f"Uploading file: {file.filename}")
    
    try:
        # Read file content
        content = await file.read()
        
        # Handle different file types
        if file.filename.endswith('.pdf'):
            # For PDF files, try to extract text
            try:
                import PyPDF2
                import io
                
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
                text_content = ""
                for page in pdf_reader.pages:
                    text_content += page.extract_text() + "\n"
                    
            except Exception as e:
                logger.error(f"PDF extraction failed: {e}")
                return UploadResponse(
                    success=False,
                    message=f"Failed to extract text from PDF: {str(e)}"
                )
        else:
            # Try to decode as text
            try:
                text_content = content.decode('utf-8')
            except UnicodeDecodeError:
                return UploadResponse(
                    success=False,
                    message="File encoding not supported. Please upload UTF-8 text files or PDFs."
                )
        
        # Validate content
        if not text_content or len(text_content.strip()) < 10:
            return UploadResponse(
                success=False,
                message="Document content is too short or empty."
            )
        
        # Use filename as title if not provided
        doc_title = title or file.filename.replace('_', ' ').replace('-', ' ').rsplit('.', 1)[0]
        
        # Add document to RAG system
        rag = get_rag()
        success, doc_id = rag.add_document(doc_title, text_content, file.filename)
        
        if success:
            return UploadResponse(
                success=True,
                message=f"✅ Document '{doc_title}' uploaded successfully!",
                document_id=doc_id
            )
        else:
            return UploadResponse(
                success=False,
                message=f"❌ Failed to upload document: {doc_id}"
            )
            
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return UploadResponse(
            success=False,
            message=f"Error uploading file: {str(e)}"
        )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with hybrid search support
    
    Args:
        request: Query request with query text, top_k, and search_mode
    """
    query_logger.info(f"Query: {request.query}")
    query_logger.info(f"Mode: {getattr(request, 'search_mode', 'hybrid')}")
    
    try:
        rag = get_rag()
        
        # Get search mode (default to hybrid)
        search_mode = getattr(request, 'search_mode', 'hybrid')
        
        # Get relevant context with specified search mode
        results = rag.query(request.query, request.top_k, search_mode=search_mode)
        
        if not results:
            return QueryResponse(
                query=request.query,
                answer="I couldn't find any relevant information in the uploaded documents. Please make sure you've uploaded documents first.",
                context=[],
                search_mode=search_mode,
                timestamp=datetime.now().isoformat()
            )
        
        # Format context for LLM
        context_text = rag.get_context_for_query(request.query, request.top_k, search_mode=search_mode)
        
        # Generate answer using LLM (if available) or create a clean summary
        try:
            from config.llm_config import get_llm
            
            llm = get_llm(provider=request.llm_provider, model=request.llm_model)
            
            prompt = f"""Based on the following context from uploaded documents, provide a clear and concise answer to the question.
Do not mention the document structure or chunk numbers. Just provide the answer naturally.

Context:
{context_text}

Question: {request.query}

Answer:"""
            
            answer = llm.invoke(prompt).content
            
        except Exception as e:
            logger.warning(f"LLM generation failed, creating summary from context: {e}")
            
            # Fallback: Create a clean summary from the top results
            if results:
                # Extract just the content from top chunks, removing metadata
                relevant_texts = []
                for result in results[:3]:  # Use top 3 results
                    content = result['content'].strip()
                    # Clean up any formatting issues
                    content = content.replace('\n', ' ').replace('  ', ' ')
                    relevant_texts.append(content)
                
                # Create a clean answer
                if len(relevant_texts) == 1:
                    answer = relevant_texts[0]
                else:
                    # Combine multiple chunks into a coherent answer
                    answer = " ".join(relevant_texts)
                
                # Add a prefix to indicate this is from the documents
                answer = f"Based on the uploaded documents:\n\n{answer}"
            else:
                answer = "I couldn't find relevant information to answer your question."
        
        return QueryResponse(
            query=request.query,
            answer=answer,
            context=results,
            search_mode=search_mode,
            timestamp=datetime.now().isoformat()
        )
        
        query_logger.info(f"Response: {answer[:100]}...")  # Log first 100 chars of response
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/documents", response_model=List[DocumentInfo])
async def get_documents():
    """Get all uploaded documents"""
    logger.info("Retrieving all documents")
    
    try:
        rag = get_rag()
        documents = rag.get_documents()
        return documents
        
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document"""
    logger.info(f"Deleting document: {doc_id}")
    
    try:
        rag = get_rag()
        success = rag.delete_document(doc_id)
        
        if success:
            return {"message": f"Document {doc_id} deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")


@app.post("/calculate")
async def calculate_expression(request: dict):
    """
    Perform mathematical calculation using the Calculator Agent logic.
    Supports both raw expressions and natural language.
    """
    logger.info(f"Calculation request: {request.get('expression', '')}")
    
    try:
        expression = request.get("expression", "")
        
        if not expression:
            raise HTTPException(status_code=400, detail="Expression is required")
        
        llm_provider = request.get("llm_provider", "gemini")
        llm_model = request.get("llm_model")
        
        # Use the calculator agent logic
        from agents.calculator_agent import calculator_node
        
        # Mock the state for the calculator node
        state = {
            "task": expression,
            "llm_provider": llm_provider,
            "llm_model": llm_model
        }
        result_state = calculator_node(state)
        
        return {
            "expression": expression,
            "result": result_state.get("calculator_result", "Could not calculate"),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Calculation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Calculation failed: {str(e)}")


@app.post("/search")
async def web_search(request: dict):
    """
    Perform web search using the Web Search Agent logic.
    Supports natural language search queries.
    """
    query_logger.info(f"Search request: {request.get('query', '')}")
    
    try:
        query = request.get("query", "")
        
        if not query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        llm_provider = request.get("llm_provider", "gemini")
        llm_model = request.get("llm_model")
        
        # Use the web search agent logic
        from agents.websearch_agent import websearch_node
        
        # Mock the state for the websearch node
        state = {
            "task": query,
            "llm_provider": llm_provider,
            "llm_model": llm_model
        }
        result_state = websearch_node(state)
        
        return {
            "query": query,
            "results": result_state.get("raw_websearch_results", []),
            "answer": result_state.get("websearch_result", ""),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")



@app.post("/chat")
async def agentic_chat(request: dict):
    """
    Perform agentic chat using the full LangGraph workflow.
    Intelligently routes the query to the best agent(s).
    """
    query = request.get("query", "")
    llm_provider = request.get("llm_provider", "gemini")
    llm_model = request.get("llm_model")
    
    query_logger.info(f"Agentic chat request: {query} (using {llm_provider})")
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        # Create and run the graph
        graph = create_graph()
        
        # Initial state
        initial_state = {
            "task": query,
            "messages": [],
            "routing_decisions": [],
            "llm_provider": llm_provider,
            "llm_model": llm_model
        }
        
        # Run the graph
        final_state = graph.invoke(initial_state)
        
        # Synthesize result based on what agent was used
        routing = final_state.get("routing_decisions", [])
        
        # Format the response
        response = {
            "query": query,
            "answer": "",
            "agent": "assistant",
            "results": [],
            "routing": routing,
            "timestamp": datetime.now().isoformat()
        }
        
        # Check which agents were involved and collect their results
        # Determine primary agent based on who produced the final/main answer
        
        # Default to assistant
        response["agent"] = "assistant"
        
        # If RAG produced a result, it should usually be primary if it was successful
        if final_state.get("rag_result"):
            response["answer"] = final_state.get("rag_result", "")
            response["agent"] = "rag"
            
            # If websearch ALSO produced a result (unlikely in simple fallback, but possible in parallel)
            # Append it but keep RAG as the primary agent if the user asked about internal docs
            if final_state.get("websearch_result"):
                response["answer"] += f"\n\n--- Web Search ---\n\n{final_state.get('websearch_result')}"
        
        # If RAG failed or didn't run, but Websearch did
        elif final_state.get("websearch_result"):
            response["answer"] = final_state.get("websearch_result", "")
            response["agent"] = "websearch"
            response["results"] = final_state.get("raw_websearch_results", [])
            
        # Calculator takes precedence if it was effectively used for math
        # (Usually calculator is a standalone task)
        if final_state.get("calculator_result"):
            calc_ans = final_state.get("calculator_result", "")
            if response["answer"]:
                response["answer"] += f"\n\n--- Calculation ---\n\nResult: {calc_ans}"
            else:
                response["answer"] = f"The result is: {calc_ans}"
                response["agent"] = "calculator" # Only set as agent if it's the only/main thing

        # If no agents produced a result (e.g., immediate FINISH)
        if not response["answer"]:
            if final_state.get("messages"):
                response["answer"] = final_state["messages"][-1].content
            else:
                response["answer"] = "I processed your request but didn't produce a specific answer."

        query_logger.info(f"Agent: {response.get('agent')}")
        query_logger.info(f"Final Answer: {response.get('answer')[:200]}...") # Log summary of answer
        
        return response
        
    except Exception as e:
        logger.error(f"Agentic chat failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Agentic chat failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Detailed health check"""
    logger.info("Detailed health check requested")
    
    try:
        rag = get_rag()
        num_docs = len(rag.get_documents())
        
        return {
            "status": "healthy",
            "version": "2.0.0",
            "timestamp": datetime.now().isoformat(),
            "documents_count": num_docs,
            "vector_store": "ChromaDB"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}


if __name__ == "__main__":
    logger.info("Starting Simple RAG System API")
    uvicorn.run(app, host="0.0.0.0", port=8000)
