"""Individual MCP tool implementations."""

from mcp_server.tools.calculator import run_calculator
from mcp_server.tools.document_search import run_document_search
from mcp_server.tools.github_search import run_github_search
from mcp_server.tools.web_search import run_web_search

__all__ = [
    "run_calculator",
    "run_document_search",
    "run_github_search",
    "run_web_search",
]
