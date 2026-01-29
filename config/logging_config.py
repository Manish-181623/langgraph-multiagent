import logging
import logging.handlers
import sys
from pathlib import Path

# Constants
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

# Log Files
SYSTEM_LOG_FILE = LOG_DIR / "system.log"
QUERIES_LOG_FILE = LOG_DIR / "queries.log"
RAG_DEBUG_LOG_FILE = LOG_DIR / "rag_debug.log"

MAX_BYTES = 10 * 1024 * 1024  # 10 MB
BACKUP_COUNT = 5

# Formats
SYSTEM_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
QUERY_FORMAT = "%(asctime)s - %(message)s"  # Simplified for readability of conversation flow
RAG_DEBUG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"

def get_file_handler(filename, formatter_str):
    """Helper to create a rotating file handler"""
    handler = logging.handlers.RotatingFileHandler(
        filename, 
        maxBytes=MAX_BYTES, 
        backupCount=BACKUP_COUNT,
        encoding='utf-8'
    )
    handler.setFormatter(logging.Formatter(formatter_str))
    return handler

def setup_logging(level=logging.INFO):
    """
    Setup centralized logging configuration with multiple loggers.
    """
    # 1. Configure Root Logger (System functionality)
    # -----------------------------------------------
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear existing handlers to avoid duplicates
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    # System Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(SYSTEM_FORMAT))
    root_logger.addHandler(console_handler)
    
    # System File Handler
    system_file_handler = get_file_handler(SYSTEM_LOG_FILE, SYSTEM_FORMAT)
    root_logger.addHandler(system_file_handler)
    
    # 2. Configure Query Logger (User interactions)
    # ---------------------------------------------
    query_logger = logging.getLogger("query_logger")
    query_logger.setLevel(logging.INFO)
    query_logger.propagate = False # Don't bubble up to root
    
    query_file_handler = get_file_handler(QUERIES_LOG_FILE, QUERY_FORMAT)
    query_logger.addHandler(query_file_handler)
    
    # 3. Configure RAG Debug Logger (Hybrid search details)
    # -----------------------------------------------------
    rag_logger = logging.getLogger("rag_debugger")
    rag_logger.setLevel(logging.INFO)
    rag_logger.propagate = False # Don't bubble up to root (keep debugs out of system log)
    
    rag_file_handler = get_file_handler(RAG_DEBUG_LOG_FILE, RAG_DEBUG_FORMAT)
    rag_logger.addHandler(rag_file_handler)

    # Reduce noise from external libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    
    # Return a dict for easy access, though getLogger by name works globally
    return {
        "system": root_logger,
        "query": query_logger,
        "rag": rag_logger
    }
