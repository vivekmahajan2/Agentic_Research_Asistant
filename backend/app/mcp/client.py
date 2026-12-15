"""MCP client managing dynamic tool discovery and execution via FastMCP."""

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional, TypeVar

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from app.mcp.discovery import MCPToolSpec
from app.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")
DEFAULT_SERVER_PATH = (
    Path(__file__).resolve().parent.parent.parent / "mcp_server" / "server.py"
)


def _run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely from either sync or running-loop contexts."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result()


def _extract_tool_payload(result: Any) -> Any:
    """Normalize FastMCP CallToolResult into JSON-serializable Python data."""
    if hasattr(result, "data") and result.data is not None:
        return result.data

    content_items = getattr(result, "content", None) or []
    texts: List[str] = []
    for item in content_items:
        text = getattr(item, "text", None)
        if text is not None:
            texts.append(text)

    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except json.JSONDecodeError:
            return texts[0]
    if texts:
        return "\n".join(texts)
    return str(result)


class MCPToolClient:
    """Connects to the MCP server to dynamically discover and invoke tools."""

    def __init__(
        self,
        server_target: Any | None = None,
        python_executable: Optional[str] = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.server_target = server_target or DEFAULT_SERVER_PATH
        self.python_executable = python_executable or sys.executable
        self.timeout_seconds = timeout_seconds

    def _build_client(self) -> Client:
        """Create a FastMCP Client using stdio transport for scripts or direct server objects."""
        if isinstance(self.server_target, (str, Path)):
            script_path = Path(self.server_target)
            transport = StdioTransport(
                command=self.python_executable,
                args=[str(script_path)],
            )
            return Client(transport)
        return Client(self.server_target)

    async def alist_tools(self) -> List[MCPToolSpec]:
        """Discover available tools dynamically from the MCP server."""
        async with self._build_client() as client:
            tools = await asyncio.wait_for(
                client.list_tools(),
                timeout=self.timeout_seconds,
            )

        specs: List[MCPToolSpec] = []
        for tool in tools:
            schema = getattr(tool, "input_schema", None)
            if schema is None:
                schema = getattr(tool, "inputSchema", None)
            schema = schema or {}
            specs.append(
                MCPToolSpec(
                    name=str(tool.name),
                    description=str(getattr(tool, "description", "") or ""),
                    input_schema=dict(schema),
                )
            )
        logger.info("Discovered %d MCP tools: %s", len(specs), [s.name for s in specs])
        return specs

    def list_tools(self) -> List[MCPToolSpec]:
        """Synchronous wrapper for dynamic MCP tool discovery."""
        return _run_coro_sync(self.alist_tools())

    async def acall_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Invoke a single MCP tool by name with timeout and error handling."""
        effective_timeout = timeout_seconds or self.timeout_seconds
        args = arguments or {}

        try:
            async with self._build_client() as client:
                raw_result = await asyncio.wait_for(
                    client.call_tool(tool_name, args),
                    timeout=effective_timeout,
                )
            payload = _extract_tool_payload(raw_result)
            is_error = bool(getattr(raw_result, "is_error", False))
            return {
                "tool": tool_name,
                "arguments": args,
                "success": not is_error,
                "output": payload,
                "error": str(payload) if is_error else None,
            }
        except asyncio.TimeoutError:
            msg = f"MCP tool '{tool_name}' timed out after {effective_timeout}s."
            logger.error(msg)
            return {
                "tool": tool_name,
                "arguments": args,
                "success": False,
                "output": None,
                "error": msg,
            }
        except Exception as exc:
            msg = f"MCP tool '{tool_name}' failed: {exc}"
            logger.exception(msg)
            return {
                "tool": tool_name,
                "arguments": args,
                "success": False,
                "output": None,
                "error": msg,
            }

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for MCP tool execution."""
        return _run_coro_sync(
            self.acall_tool(
                tool_name=tool_name,
                arguments=arguments,
                timeout_seconds=timeout_seconds,
            )
        )
