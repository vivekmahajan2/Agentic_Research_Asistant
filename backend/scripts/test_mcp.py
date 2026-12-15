"""Standalone script to verify Phase 4 MCP server, dynamic discovery, and tool calls."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.mcp.client import MCPToolClient  # noqa: E402
from app.mcp.discovery import convert_mcp_tools_to_openai_tools  # noqa: E402


def main() -> int:
    """Connect to the FastMCP server via stdio, discover tools, and test calculator."""
    client = MCPToolClient()
    specs = client.list_tools()
    print(f"Discovered {len(specs)} MCP tool(s):")
    for spec in specs:
        print(f"  - {spec.name}: {spec.description.splitlines()[0]}")

    openai_schemas = convert_mcp_tools_to_openai_tools(specs)
    print(f"Converted {len(openai_schemas)} tool schema(s) for LLM bind_tools().")

    calc_result = client.call_tool("calculator", {"expression": "(25 * 4) + sqrt(144)"})
    print("Calculator test result:", calc_result)
    if not calc_result.get("success") or calc_result["output"]["result"] != 112:
        print("ERROR: Calculator tool verification failed.")
        return 1

    print("SUCCESS: Phase 4 MCP server and dynamic discovery verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
