"""Dynamic MCP tool discovery helpers and LLM schema adapters."""

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class MCPToolSpec(BaseModel):
    """Normalized metadata for a dynamically discovered MCP tool."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = Field(default_factory=dict)


def convert_mcp_tools_to_openai_tools(
    tools: List[MCPToolSpec],
) -> List[Dict[str, Any]]:
    """Convert MCP tool specifications into OpenAI/Groq function-calling tool schemas."""
    formatted: List[Dict[str, Any]] = []
    for tool in tools:
        parameters = dict(tool.input_schema or {})
        if "type" not in parameters:
            parameters["type"] = "object"
        if "properties" not in parameters:
            parameters["properties"] = {}

        formatted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or f"MCP tool '{tool.name}'",
                    "parameters": parameters,
                },
            }
        )
    return formatted


def format_tools_for_prompt(tools: List[MCPToolSpec]) -> str:
    """Format discovered MCP tools as a readable catalog for the Planner prompt."""
    if not tools:
        return "No external MCP tools are currently available."

    lines: List[str] = []
    for tool in tools:
        first_line = (tool.description or "").strip().splitlines()[0] if tool.description else "No description"
        lines.append(f"- {tool.name}: {first_line}")
    return "\n".join(lines)
