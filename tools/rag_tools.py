# tools/rag_tools.py
from langchain.tools import tool
import json
from pathlib import Path

@tool
def search_knowledge_base(query: str) -> str:
    """
    Searches internal knowledge base for relevant documents.
    
    Args:
        query: Search query for knowledge base
    
    Returns:
        Relevant document snippets with citations
    """
    try:
        from rag_system.simple_rag import get_rag
        
        # Use the centralized RAG instance
        rag = get_rag()
        
        # Perform search using default hybrid mode
        results = rag.query(query, top_k=3)
        
        if results:
            output = "Found relevant information in knowledge base:\n\n"
            for i, result in enumerate(results, 1):
                metadata = result['metadata']
                content = result['content']
                score = result.get('score', 0)
                
                output += f"{i}. {metadata['title']} (Score: {score:.2f})\n"
                output += f"   Snippet: {content}...\n\n"
            return output
        else:
            return "No specific information found in the knowledge base for this query. The knowledge base might be empty or missing relevant documents."
            
    except Exception as e:
        return f"Error searching knowledge base: {str(e)}"

@tool
def retrieve_document(doc_id: str) -> str:
    """
    Retrieves a specific document by ID from the knowledge base.
    
    Args:
        doc_id: Document identifier
    
    Returns:
        Document content
    """
    try:
        from rag_system.simple_rag import get_rag
        
        rag = get_rag()
        documents = rag.get_documents()
        
        for doc in documents:
            if doc["id"] == doc_id:
                # We need to fetch the content. Since simple_rag stores metadata separately
                # but chunks in vector store, we might not have full content easily accessible here
                # without reconstruction. For now, let's return metadata.
                return f"Document Found: {doc['title']} ({doc['doc_type']})\nUploaded: {doc['uploaded_at']}"
        
        return f"Document {doc_id} not found."
        
    except Exception as e:
        return f"Error retrieving document: {str(e)}"

@tool
def add_document(title: str, content: str, filename: str = None) -> str:
    """
    Adds a new document to the knowledge base.
    
    Args:
        title: Document title
        content: Document content
        filename: Optional filename
    
    Returns:
        Status message
    """
    try:
        from rag_system.simple_rag import get_rag
        
        rag = get_rag()
        success, result = rag.add_document(title, content, filename)
        
        if success:
            return f"✅ Document '{title}' added successfully with ID: {result}"
        else:
            return f"❌ Failed to add document: {result}"
            
    except Exception as e:
        return f"Error adding document: {str(e)}"

rag_tools = [search_knowledge_base, retrieve_document, add_document]