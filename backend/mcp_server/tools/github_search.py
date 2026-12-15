"""GitHub repository search tool using the GitHub REST API."""

import os
from typing import Any, Dict, List

import httpx

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"


def run_github_search(
    query: str,
    max_results: int = 5,
    timeout_seconds: int = 10,
) -> Dict[str, Any]:
    """Search public GitHub repositories and return structured repository metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "success": False,
            "query": query,
            "results": [],
            "error": "GitHub search query cannot be empty.",
        }

    clamped_max = max(1, min(int(max_results), 10))
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "agentic-research-assistant",
    }
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.get(
                GITHUB_SEARCH_URL,
                params={
                    "q": cleaned_query,
                    "sort": "stars",
                    "order": "desc",
                    "per_page": clamped_max,
                },
                headers=headers,
            )
            response.raise_for_status()
            payload = response.json()

        items = payload.get("items", []) or []
        formatted: List[Dict[str, Any]] = []
        for repo in items[:clamped_max]:
            formatted.append(
                {
                    "name": repo.get("full_name", ""),
                    "description": repo.get("description") or "",
                    "url": repo.get("html_url", ""),
                    "stars": int(repo.get("stargazers_count", 0)),
                    "language": repo.get("language") or "Unknown",
                    "updated_at": repo.get("updated_at", ""),
                }
            )
        return {
            "success": True,
            "query": cleaned_query,
            "results": formatted,
            "error": None,
        }
    except httpx.HTTPStatusError as exc:
        return {
            "success": False,
            "query": cleaned_query,
            "results": [],
            "error": f"GitHub API HTTP error ({exc.response.status_code}): {exc.response.text[:200]}",
        }
    except Exception as exc:
        return {
            "success": False,
            "query": cleaned_query,
            "results": [],
            "error": f"GitHub search failed: {exc}",
        }
