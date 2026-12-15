"""MCP client and dynamic tool discovery adapters."""

from app.mcp.client import MCPToolClient
from app.mcp.discovery import (
    MCPToolSpec,
    convert_mcp_tools_to_openai_tools,
    format_tools_for_prompt,
)

__all__ = [
    "MCPToolClient",
    "MCPToolSpec",
    "convert_mcp_tools_to_openai_tools",
    "format_tools_for_prompt",
]
