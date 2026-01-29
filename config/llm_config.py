# config/llm_config.py
import os
import time
import threading
from datetime import datetime, timedelta
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Rate limiting configuration
API_RATE_LIMIT = 15  # seconds between calls (conservative: 4 requests/minute = 15s apart)
_last_api_call = None
_rate_limit_lock = threading.Lock()

def rate_limit_api_calls():
    """Rate limit API calls to avoid quota exhaustion"""
    global _last_api_call
    
    with _rate_limit_lock:
        current_time = datetime.now()
        
        if _last_api_call is not None:
            time_since_last = (current_time - _last_api_call).total_seconds()
            
            if time_since_last < API_RATE_LIMIT:
                wait_time = API_RATE_LIMIT - time_since_last
                print(f"Rate limiting: waiting {wait_time:.1f} seconds to avoid API quota limits")
                time.sleep(wait_time)
        
        _last_api_call = datetime.now()

# Global LLM instances cache
_llm_cache = {}
_llm_lock = threading.Lock()

def get_llm(provider: str = None, model: str = None, temperature: float = 0) -> any:
    """
    Get configured LLM instance with caching.
    Supports 'gemini' and 'groq' providers.
    """
    global _llm_cache
    
    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    
    if model is None:
        if provider == "gemini":
            model = os.getenv("LLM_MODEL", "gemini-2.5-flash")
        elif provider == "groq":
            model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        else:
            model = "default"
            
    cache_key = f"{provider}:{model}:{temperature}"
    
    with _llm_lock:
        if cache_key in _llm_cache:
            return _llm_cache[cache_key]
        
        # Rate limit before creating new instance (mostly for Gemini free tier)
        if provider == "gemini":
            rate_limit_api_calls()
        
        instance = None
        
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            instance = ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                max_retries=1,
                timeout=30
            )
        elif provider == "groq":
            try:
                from langchain_groq import ChatGroq
                instance = ChatGroq(
                    model=model,
                    temperature=temperature,
                    groq_api_key=os.getenv("GROQ_API_KEY"),
                    max_retries=2,
                    timeout=30
                )
            except ImportError:
                print("Error: langchain-groq not installed. Please install it to use Groq.")
                # Fallback to gemini if groq is requested but not available
                return get_llm(provider="gemini", temperature=temperature)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
            
        _llm_cache[cache_key] = instance
        return instance

def get_embeddings(model: str = None):
    """
    Get configured embeddings instance.
    
    Args:
        model: Model name to use (defaults to local model)
    
    Returns:
        Configured embeddings instance
    """
    # Force local embeddings to avoid API quota issues
    print("Using local sentence-transformers embeddings...")
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        return HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as fallback_error:
        print(f"Local embeddings failed: {fallback_error}")
        raise fallback_error
