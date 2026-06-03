from __future__ import annotations

import os
from typing import Any

try:
    from langchain_community.tools.tavily_search import TavilySearchResults
except ImportError:  # Optional dependency
    TavilySearchResults = None


def tavily_search(query: str, max_results: int) -> list[dict[str, Any]]:
    if TavilySearchResults is None or not os.getenv("TAVILY_API_KEY"):
        return []

    try:
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
    except Exception:
        return []

    normalized: list[dict[str, Any]] = []
    for item in results or []:
        normalized.append(
            {
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "published_at": item.get("published_at") or item.get("published_date"),
                "snippet": item.get("content") or item.get("snippet") or "",
                "source": item.get("source"),
            }
        )
    return normalized
