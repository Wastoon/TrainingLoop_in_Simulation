"""FastMCP adapter wrapping G1MCPGateway (falls back cleanly to JSON-RPC transports)."""

from __future__ import annotations

import json
from typing import Any, Dict

from roboticx_sim_harness.config import MCPServerConfig
from roboticx_sim_harness.mcp_server.gateway import G1MCPGateway
from roboticx_sim_harness.mcp_server.transports import (
    run_stdio_jsonrpc_loop,
    serve_streamable_http,
)


def build_fastmcp_server(
    gateway: G1MCPGateway,
    server_name: str = "roboticx-g1-harness",
) -> Any:
    """Register all 16 tools and 2 resources on a FastMCP server instance."""
    try:
        from fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "fastmcp is not installed. Install `.[mcp]` or run with prefer_fastmcp=False "
            "to use the built-in JSON-RPC stdio / streamable-http transports."
        ) from exc

    mcp = FastMCP(server_name)

    for tool_def in gateway.list_tools():
        tool_name = tool_def["name"]
        tool_desc = tool_def["description"]

        def _make_handler(tname: str) -> Any:
            def _handler(**kwargs: Any) -> Dict[str, Any]:
                return gateway.call_tool(tname, kwargs)

            _handler.__name__ = tname
            return _handler

        mcp.tool(name=tool_name, description=tool_desc)(_make_handler(tool_name))

    @mcp.resource("g1://embodiment/specs")
    def _embodiment_specs() -> str:
        return json.dumps(gateway.read_resource("g1://embodiment/specs"))

    @mcp.resource("g1://skills/active")
    def _active_skills() -> str:
        return json.dumps(gateway.read_resource("g1://skills/active"))

    return mcp


def run_mcp_server(
    gateway: G1MCPGateway,
    config: MCPServerConfig,
    prefer_fastmcp: bool = True,
) -> None:
    """Launch MCP server using stdio or streamable-http transport."""
    if prefer_fastmcp:
        try:
            mcp = build_fastmcp_server(gateway, server_name=config.server_name)
            if config.transport == "stdio":
                mcp.run(transport="stdio")
                return
            mcp.run(
                transport="streamable-http",
                host=config.host,
                port=config.port,
                path=config.path,
            )
            return
        except RuntimeError:
            pass

    if config.transport == "stdio":
        run_stdio_jsonrpc_loop(gateway)
    else:
        serve_streamable_http(
            gateway, host=config.host, port=config.port, path=config.path
        )
