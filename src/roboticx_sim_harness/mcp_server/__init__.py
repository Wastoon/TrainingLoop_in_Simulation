"""Layer 3 MCP gateway exposing 16 tools and 2 resources over stdio & streamable-http."""

from roboticx_sim_harness.mcp_server.fastmcp_app import (
    build_fastmcp_server,
    run_mcp_server,
)
from roboticx_sim_harness.mcp_server.gateway import (
    G1MCPGateway,
    MCPResourceDefinition,
    MCPToolDefinition,
)
from roboticx_sim_harness.mcp_server.transports import (
    handle_streamable_http_request,
    run_stdio_jsonrpc_loop,
    serve_streamable_http,
)

__all__ = [
    "G1MCPGateway",
    "MCPResourceDefinition",
    "MCPToolDefinition",
    "build_fastmcp_server",
    "handle_streamable_http_request",
    "run_mcp_server",
    "run_stdio_jsonrpc_loop",
    "serve_streamable_http",
]
