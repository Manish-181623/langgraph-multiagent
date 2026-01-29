# tools/search_tools.py
from langchain.tools import tool
try:
    from ddgs import DDGS
except ImportError:
    # Fallback if the package is missing
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

@tool
def web_search(query: str) -> list:
    """
    Searches the web for information using DuckDuckGo.
    
    Args:
        query: Search query string
    
    Returns:
        List of results with snippets and URLs
    """
    if DDGS is None:
        return "Error: duckduckgo-search or ddgs package not installed."
        
    try:
        with DDGS() as ddgs:
            results = []
            # Use region='us-en' for better English results
            for r in ddgs.text(query, region='us-en', max_results=5):
                results.append({
                    "title": r.get('title', 'No Title'),
                    "body": r.get('body', ''),
                    "snippet": r.get('body', ''),
                    "href": r.get('href', ''),
                    "url": r.get('href', '')
                })
            
            if not results:
                return "No results found."
            return results
    except Exception as e:
        error_msg = str(e)
        return f"Error performing search: {error_msg}"

@tool
def news_search(query: str) -> list:
    """
    Searches for recent news articles using DuckDuckGo.
    
    Args:
        query: News search query
    
    Returns:
        List of recent news articles related to the query
    """
    if DDGS is None:
        return "Error: duckduckgo-search or ddgs package not installed."
        
    try:
        with DDGS() as ddgs:
            results = []
            # Use region='us-en' for better English results
            for r in ddgs.news(query, region='us-en', max_results=5):
                results.append({
                    "title": r.get('title', 'No Title'),
                    "body": r.get('body', ''),
                    "snippet": r.get('body', ''),
                    "url": r.get('url', ''),
                    "date": str(r.get('date', ''))
                })
            
            if not results:
                return "No news results found."
            return results
    except Exception as e:
        return f"Error performing news search: {str(e)}"

search_tools = [web_search, news_search]