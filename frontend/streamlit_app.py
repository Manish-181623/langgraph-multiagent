# frontend/streamlit_app.py
import streamlit as st
import requests
import json
from datetime import datetime
from typing import List, Dict

# API Configuration
API_BASE_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="Multi-Agent RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #2ca02c, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .agent-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .document-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
        color: #2c3e50;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        color: #2c3e50;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        color: #1565c0;
    }
    .assistant-message {
        background-color: #f1f8e9;
        border-left: 4px solid #8bc34a;
        color: #33691e;
    }
    .calculator-message {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        color: #e65100;
    }
    .websearch-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
        color: #4a148c;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .search-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
        font-weight: bold;
        margin-right: 0.5rem;
    }
    .badge-vector {
        background-color: #2196f3;
        color: white;
    }
    .badge-keyword {
        background-color: #ff9800;
        color: white;
    }
    .badge-hybrid {
        background-color: #9c27b0;
        color: white;
    }
    .score-display {
        color: #666;
        font-size: 0.875rem;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'current_mode' not in st.session_state:
    st.session_state.current_mode = "rag"  # rag, calculator, websearch, auto
if 'search_mode' not in st.session_state:
    st.session_state.search_mode = "hybrid"  # hybrid, vector, keyword
if 'llm_provider' not in st.session_state:
    st.session_state.llm_provider = "gemini"
if 'llm_model' not in st.session_state:
    st.session_state.llm_model = None


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def upload_document(file, title=None):
    """Upload a document to the RAG system"""
    try:
        files = {"file": (file.name, file, file.type)}
        data = {}
        if title:
            data["title"] = title
        
        response = requests.post(
            f"{API_BASE_URL}/upload",
            files=files,
            data=data,
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"success": False, "message": f"Upload failed: {response.text}"}
    except Exception as e:
        return {"success": False, "message": f"Error: {str(e)}"}


def query_documents(query: str, top_k: int = 3, search_mode: str = "hybrid"):
    """Query the RAG system with specified search mode"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={
                "query": query, 
                "top_k": top_k, 
                "search_mode": search_mode,
                "llm_provider": st.session_state.llm_provider,
                "llm_model": st.session_state.llm_model
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except Exception as e:
        st.error(f"Query failed: {str(e)}")
        return None


def calculate(expression: str):
    """Perform mathematical calculation via API"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/calculate",
            json={
                "expression": expression,
                "llm_provider": st.session_state.llm_provider,
                "llm_model": st.session_state.llm_model
            },
            timeout=20
        )
        
        if response.status_code == 200:
            result_data = response.json()
            return {"success": True, "result": result_data["result"]}
        else:
            return {"success": False, "message": f"Calculation failed: {response.text}"}
    except Exception as e:
        return {"success": False, "message": f"Error: {str(e)}"}


def web_search(query: str):
    """
    Perform web search by calling the backend API.
    Delegates to the robust Web Search Agent on the backend.
    """
    try:
        response = requests.post(
            f"{API_BASE_URL}/search",
            json={
                "query": query,
                "llm_provider": st.session_state.llm_provider,
                "llm_model": st.session_state.llm_model
            },
            timeout=60  # Search can take a bit longer
        )
        
        if response.status_code == 200:
            result_data = response.json()
            return {
                "success": True, 
                "results": result_data.get("results", []),
                "answer": result_data.get("answer", "")
            }
        else:
            return {"success": False, "message": f"Search failed: {response.text}"}
    except Exception as e:
        return {"success": False, "message": f"Error: {str(e)}"}


def agentic_chat(query: str):
    """
    Call the backend agentic chat endpoint for smart routing.
    """
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={
                "query": query,
                "llm_provider": st.session_state.llm_provider,
                "llm_model": st.session_state.llm_model
            },
            timeout=120  # Agentic workflow can take longer
        )
        
        if response.status_code == 200:
            return {"success": True, "data": response.json()}
        else:
            return {"success": False, "message": f"Agentic chat failed: {response.text}"}
    except Exception as e:
        return {"success": False, "message": f"Error: {str(e)}"}


def get_documents():
    """Get all uploaded documents"""
    try:
        response = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            return []
    except Exception as e:
        st.error(f"Failed to fetch documents: {str(e)}")
        return []


def delete_document(doc_id: str):
    """Delete a document"""
    try:
        response = requests.delete(f"{API_BASE_URL}/documents/{doc_id}", timeout=10)
        return response.status_code == 200
    except Exception as e:
        st.error(f"Failed to delete document: {str(e)}")
        return False


# Main app
def main():
    # Header
    st.markdown('<div class="main-header">🤖 Multi-Agent RAG System</div>', unsafe_allow_html=True)
    st.markdown("**RAG** • **Calculator** • **Web Search** - All in one intelligent system")
    
    # Check API health
    api_healthy = check_api_health()
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 Agent Mode")
        
        mode = st.radio(
            "Select Agent",
            ["📚 RAG (Documents)", "🔢 Calculator", "🌐 Web Search", "🤖 Auto (Smart Routing)"],
            index=0
        )
        
        if "RAG" in mode:
            st.session_state.current_mode = "rag"
        elif "Calculator" in mode:
            st.session_state.current_mode = "calculator"
        elif "Web Search" in mode:
            st.session_state.current_mode = "websearch"
        else:
            st.session_state.current_mode = "auto"
        
        st.markdown("---")
        
        # RAG-specific controls
        if st.session_state.current_mode in ["rag", "auto"]:
            st.markdown("### 📁 Document Management")
            
            if not api_healthy:
                st.error("⚠️ Backend not running")
                st.code("python backend/main.py", language="bash")
            else:
                # Search mode selector
                st.markdown("#### 🔍 Search Mode")
                search_mode = st.radio(
                    "Select search strategy",
                    ["🎯 Hybrid (Best)", "📊 Vector Only", "🔤 Keyword Only"],
                    index=0,
                    help="Hybrid combines vector and keyword search for best results"
                )
                
                if "Hybrid" in search_mode:
                    st.session_state.search_mode = "hybrid"
                elif "Vector" in search_mode:
                    st.session_state.search_mode = "vector"
                else:
                    st.session_state.search_mode = "keyword"
                
                st.markdown("---")
                
                # Upload section
                st.markdown("#### Upload Document")
                uploaded_file = st.file_uploader(
                    "Choose a file",
                    type=["txt", "pdf", "md"],
                    help="Upload text files, PDFs, or markdown files"
                )
                
                custom_title = st.text_input(
                    "Custom Title (optional)",
                    placeholder="Leave empty to use filename"
                )
                
                if st.button("📤 Upload", type="primary", use_container_width=True):
                    if uploaded_file:
                        with st.spinner("Uploading document..."):
                            result = upload_document(uploaded_file, custom_title or None)
                            
                            if result.get("success"):
                                st.success(result.get("message"))
                                st.session_state.documents = get_documents()
                                st.rerun()
                            else:
                                st.error(result.get("message"))
                    else:
                        st.warning("Please select a file first")
                
                st.markdown("---")
                
                # Documents list
                st.markdown("#### 📚 Uploaded Documents")
                
                if st.button("🔄 Refresh", use_container_width=True):
                    st.session_state.documents = get_documents()
                    st.rerun()
                
                documents = get_documents()
                
                if documents:
                    st.markdown(f"**Total: {len(documents)} documents**")
                    
                    for doc in documents:
                        with st.expander(f"📄 {doc['title']}", expanded=False):
                            st.markdown(f"**Filename:** {doc['filename']}")
                            st.markdown(f"**Size:** {doc['content_length']} chars")
                            st.markdown(f"**Chunks:** {doc['num_chunks']}")
                            st.markdown(f"**Uploaded:** {doc['uploaded_at'][:10]}")
                            
                            if st.button(f"🗑️ Delete", key=f"del_{doc['id']}", use_container_width=True):
                                if delete_document(doc['id']):
                                    st.success("Document deleted!")
                                    st.session_state.documents = get_documents()
                                    st.rerun()
                                else:
                                    st.error("Failed to delete document")
                else:
                    st.info("No documents uploaded yet")
        
        # LLM Settings
        st.markdown("---")
        st.markdown("### ⚙️ LLM Settings")
        
        provider = st.selectbox(
            "LLM Provider",
            options=["gemini", "groq"],
            index=0 if st.session_state.llm_provider == "gemini" else 1,
            help="Choose the LLM provider to use for all agents."
        )
        st.session_state.llm_provider = provider
        
        if provider == "gemini":
            gemini_models = ["gemini-2.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"]
            model = st.selectbox(
                "Gemini Model",
                options=gemini_models,
                index=0,
                help="Select the specific Gemini model."
            )
            st.session_state.llm_model = model
        else:
            groq_models = ["llama-3.3-70b-versatile", "llama-3.1-70b-versatile", "mixtral-8x7b-32768", "llama3-70b-8192"]
            model = st.selectbox(
                "Groq Model",
                options=groq_models,
                index=0,
                help="Select the specific Groq model."
            )
            st.session_state.llm_model = model

        # Agent info
        st.markdown("---")
        st.markdown("### ℹ️ Agent Capabilities")
        
        with st.expander("📚 RAG Agent", expanded=False):
            st.markdown("""
            - Query uploaded documents
            - Semantic search
            - Source citations
            - Context-aware answers
            """)
        
        with st.expander("🔢 Calculator Agent", expanded=False):
            st.markdown("""
            - Basic arithmetic
            - Advanced math (sqrt, pow)
            - Equation solving
            - Statistical calculations
            """)
        
        with st.expander("🌐 Web Search Agent", expanded=False):
            st.markdown("""
            - Real-time web search
            - Latest news
            - Fact verification
            - Current information
            """)
    
    # Main content area
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Dashboard"])
    
    with tab1:
        # Mode indicator
        mode_emoji = {"rag": "📚", "calculator": "🔢", "websearch": "🌐", "auto": "🤖"}
        mode_name = {"rag": "RAG", "calculator": "Calculator", "websearch": "Web Search", "auto": "Auto"}
        
        st.markdown(f'<div class="sub-header">{mode_emoji[st.session_state.current_mode]} {mode_name[st.session_state.current_mode]} Mode</div>', unsafe_allow_html=True)
        
        # Mode-specific info
        if st.session_state.current_mode == "rag":
            documents = get_documents() if api_healthy else []
            if not documents:
                st.warning("⚠️ No documents uploaded yet. Upload documents in the sidebar to start chatting.")
            else:
                st.info(f"📚 Ready to query {len(documents)} document(s)")
        elif st.session_state.current_mode == "calculator":
            st.info("🔢 Ready to perform calculations. Try: 'What is 25 * 4 + 10?'")
        elif st.session_state.current_mode == "websearch":
            st.info("🌐 Ready to search the web. Try: 'What is the latest news about AI?'")
        else:
            st.info("🤖 Auto mode will intelligently route your query to the best agent")
        
        st.markdown("---")
        
        # Display chat history
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {message["content"]}</div>', unsafe_allow_html=True)
            else:
                agent_type = message.get("agent", "assistant")
                css_class = f"{agent_type}-message" if agent_type in ["calculator", "websearch"] else "assistant-message"
                agent_emoji = {"rag": "📚", "calculator": "🔢", "websearch": "🌐", "assistant": "🤖"}
                
                st.markdown(f'<div class="chat-message {css_class}"><strong>{agent_emoji.get(agent_type, "🤖")} {agent_type.title()}:</strong> {message["content"]}</div>', unsafe_allow_html=True)
                
                # Show context if available (for RAG) with enhanced display
                if "context" in message and message["context"]:
                    with st.expander(f"📖 View Sources ({len(message['context'])} results)", expanded=False):
                        for i, ctx in enumerate(message["context"], 1):
                            # Get search type and scores
                            search_type = ctx.get('search_type', 'unknown')
                            score = ctx.get('score', 0)
                            vector_score = ctx.get('vector_score', 0)
                            keyword_score = ctx.get('keyword_score', 0)
                            
                            # Create badge based on search type
                            if search_type == 'vector':
                                badge = '<span class="search-badge badge-vector">🎯 Vector</span>'
                            elif search_type == 'keyword':
                                badge = '<span class="search-badge badge-keyword">🔤 Keyword</span>'
                            elif search_type == 'hybrid':
                                badge = '<span class="search-badge badge-hybrid">⚡ Hybrid</span>'
                            else:
                                badge = ''
                            
                            # Format scores
                            if search_type == 'hybrid' and vector_score > 0 and keyword_score > 0:
                                score_text = f'<span class="score-display">Vector: {vector_score:.3f} | Keyword: {keyword_score:.3f} | Combined: {score:.3f}</span>'
                            else:
                                score_text = f'<span class="score-display">Score: {score:.3f}</span>'
                            
                            st.markdown(f"**Source {i}:** {ctx['metadata']['title']} {badge}", unsafe_allow_html=True)
                            st.markdown(score_text, unsafe_allow_html=True)
                            st.markdown(f"*Chunk {ctx['metadata']['chunk_index']+1}/{ctx['metadata']['total_chunks']}*")
                            st.text(ctx['content'][:200] + "..." if len(ctx['content']) > 200 else ctx['content'])
                            st.markdown("---")
        
        # Query input
        with st.form(key="query_form", clear_on_submit=True):
            col1, col2 = st.columns([5, 1])
            
            with col1:
                query = st.text_input(
                    "Ask a question",
                    placeholder=f"e.g., {get_placeholder(st.session_state.current_mode)}",
                    label_visibility="collapsed"
                )
            
            with col2:
                submit = st.form_submit_button("Send 🚀", use_container_width=True, type="primary")
        
        if submit and query:
            # Add user message to chat
            st.session_state.chat_history.append({
                "role": "user",
                "content": query
            })
            
            # Process based on mode
            with st.spinner("Processing..."):
                if st.session_state.current_mode == "rag":
                    # Use search_mode from session state
                    search_mode = st.session_state.get('search_mode', 'hybrid')
                    result = query_documents(query, search_mode=search_mode)
                    if result:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "rag",
                            "content": result["answer"],
                            "context": result.get("context", [])
                        })
                    else:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "rag",
                            "content": "Sorry, I encountered an error while processing your query."
                        })
                
                elif st.session_state.current_mode == "calculator":
                    # Simple calculation logic
                    import re
                    # Extract numbers and operators
                    calc_result = calculate(query)
                    if calc_result.get("success"):
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "calculator",
                            "content": f"The result is: {calc_result['result']}"
                        })
                    else:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "calculator",
                            "content": f"I can help with calculations. Please provide a mathematical expression."
                        })
                
                elif st.session_state.current_mode == "websearch":
                    search_result = web_search(query)
                    if search_result.get("success"):
                        results = search_result.get("results", [])
                        answer = search_result.get("answer", "")
                        
                        # Start with the answer/summary if available
                        results_text = f"{answer}\n\n" if answer else ""
                        
                        if results and isinstance(results, list):
                            results_text += "### 🌐 Search Results:\n\n"
                            for r in results:
                                if isinstance(r, dict):
                                    title = r.get('title', 'No Title')
                                    snippet = r.get('snippet', r.get('body', 'No snippet available'))
                                    url = r.get('url', r.get('href', '#'))
                                    results_text += f"**[{title}]({url})**\n{snippet}\n\n"
                        elif isinstance(results, str) and not answer:
                            # If results is a string and we don't have an answer, use it
                            results_text = results
                            
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "websearch",
                            "content": results_text
                        })
                    else:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "websearch",
                            "content": "Search functionality is currently limited."
                        })
                
                else:  # auto mode
                    # Use the backend's smart routing
                    chat_result = agentic_chat(query)
                    
                    if chat_result.get("success"):
                        data = chat_result["data"]
                        routing = data.get("routing", [])
                        agent = data.get("agent", "assistant")
                        
                        # Display routing info in a success box or similar
                        if routing:
                            with st.status(f"🤖 Routing: {' → '.join(routing)}", expanded=False):
                                st.write(f"Query processed by: {', '.join(set(routing))}")
                        
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": agent,
                            "content": data["answer"],
                            "results": data.get("results", [])  # For web search results
                        })
                    else:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "agent": "assistant",
                            "content": f"Sorry, I encountered an error in Auto mode: {chat_result.get('message')}"
                        })
            
            st.rerun()
        
        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    with tab2:
        st.markdown('<div class="sub-header">System Dashboard</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="agent-card">
                <h3>📚 RAG Agent</h3>
                <p>Status: <strong>Active</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="agent-card">
                <h3>🔢 Calculator</h3>
                <p>Status: <strong>Active</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="agent-card">
                <h3>🌐 Web Search</h3>
                <p>Status: <strong>Active</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Document statistics
        if api_healthy:
            documents = get_documents()
            
            if documents:
                st.markdown("### 📊 Document Statistics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Documents", len(documents))
                
                with col2:
                    total_chunks = sum(doc['num_chunks'] for doc in documents)
                    st.metric("Total Chunks", total_chunks)
                
                with col3:
                    total_chars = sum(doc['content_length'] for doc in documents)
                    st.metric("Total Characters", f"{total_chars:,}")
                
                st.markdown("---")
                
                # Document list
                st.markdown("### 📋 All Documents")
                
                for doc in documents:
                    st.markdown(f"""
                    <div class="document-card">
                        <h4>📄 {doc['title']}</h4>
                        <p><strong>Filename:</strong> {doc['filename']}</p>
                        <p><strong>Size:</strong> {doc['content_length']} characters | <strong>Chunks:</strong> {doc['num_chunks']}</p>
                        <p><strong>Uploaded:</strong> {doc['uploaded_at']}</p>
                    </div>
                    """, unsafe_allow_html=True)


def get_placeholder(mode):
    """Get placeholder text based on mode"""
    placeholders = {
        "rag": "What is the main topic of the documents?",
        "calculator": "What is 25 * 4 + 10?",
        "websearch": "What is the latest news about AI?",
        "auto": "Ask anything - I'll route to the right agent"
    }
    return placeholders.get(mode, "Ask me anything...")


if __name__ == "__main__":
    main()
