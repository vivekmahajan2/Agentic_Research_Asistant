"""Web search tool using ddgs with timeout and structured results."""

from typing import Any, Dict, List

from ddgs import DDGS


def run_web_search(
    query: str,
    max_results: int = 5,
    timeout_seconds: int = 10,
) -> Dict[str, Any]:
    """Search public web pages and return titles, URLs, and snippets."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "success": False,
            "query": query,
            "results": [],
            "error": "Search query cannot be empty.",
        }

    clamped_max = max(1, min(int(max_results), 10))

    try:
        raw_results = DDGS(timeout=timeout_seconds).text(
            cleaned_query,
            max_results=clamped_max,
        )
        formatted: List[Dict[str, str]] = []
        for item in raw_results or []:
            formatted.append(
                {
                    "title": str(item.get("title", "")).strip(),
                    "url": str(item.get("href", "")).strip(),
                    "snippet": str(item.get("body", "")).strip(),
                }
            )
        return {
            "success": True,
            "query": cleaned_query,
            "results": formatted,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "query": cleaned_query,
            "results": [],
            "error": f"Web search failed: {exc}",
        }
