import os
from tavily import TavilyClient

_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def web_search(query: str, max_results: int = 4) -> list[dict]:
    """Search the web and return a clean list of results."""
    response = _client.search(query=query, max_results=max_results)
    return [
    {"title": r["title"], "url": r["url"], "content": r["content"][:800]}
    for r in response.get("results", [])
]