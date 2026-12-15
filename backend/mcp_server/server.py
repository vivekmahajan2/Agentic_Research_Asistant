"""FastMCP server exposing research tools over Model Context Protocol."""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastmcp import FastMCP

# Ensure backend/ is on sys.path when executed as a standalone script
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from mcp_server.tools.calculator import run_calculator  # noqa: E402
from mcp_server.tools.document_search import run_document_search  # noqa: E402
from mcp_server.tools.github_search import run_github_search  # noqa: E402
from mcp_server.tools.web_search import run_web_search  # noqa: E402

mcp = FastMCP(
    name="AgenticResearchTools",
    instructions=(
        "Research assistant MCP server providing web search, safe arithmetic "
        "calculation, local ChromaDB document search, and GitHub repository search."
    ),
)


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Search external public websites for current facts, articles, and URLs.

    Args:
        query: Search keywords or research question.
        max_results: Maximum number of web results to return (1-10).
    """
    return run_web_search(query=query, max_results=max_results)


@mcp.tool()
def calculator(expression: str) -> Dict[str, Any]:
    """Safely evaluate a mathematical arithmetic expression.

    Supports +, -, *, /, //, %, **, parentheses, constants (pi, e), and
    functions (sqrt, abs, round, min, max, sin, cos, tan, log, log10, exp, ceil, floor).

    Args:
        expression: Arithmetic expression string, e.g. "(125 * 4.5) / sqrt(16)".
    """
    return run_calculator(expression=expression)


@mcp.tool()
def document_search(
    query: str,
    top_k: int = 5,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Search uploaded internal documents stored in the ChromaDB knowledge base.

    Args:
        query: Semantic search query for uploaded documents.
        top_k: Number of matching document chunks to return (1-20).
        filename: Optional exact filename filter (e.g. "paper.pdf").
    """
    return run_document_search(query=query, top_k=top_k, filename=filename)


@mcp.tool()
def github_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Search public GitHub repositories by topic, library, or keywords.

    Args:
        query: Repository search query, e.g. "langgraph agentic rag".
        max_results: Maximum number of repositories to return (1-10).
    """
    return run_github_search(query=query, max_results=max_results)


if __name__ == "__main__":
    mcp.run()
