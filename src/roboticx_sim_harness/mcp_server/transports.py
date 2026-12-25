"""Dual MCP transports: stdio (local) and streamable-http (remote GPU DevBox)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
from typing import Dict, IO, Optional, Tuple

from roboticx_sim_harness.mcp_server.gateway import G1MCPGateway


def run_stdio_jsonrpc_loop(
    gateway: G1MCPGateway,
    in_stream: Optional[IO[str]] = None,
    out_stream: Optional[IO[str]] = None,
) -> int:
    """Process newline-delimited JSON-RPC 2.0 MCP requests over stdio streams."""
    src = in_stream if in_stream is not None else sys.stdin
    dst = out_stream if out_stream is not None else sys.stdout
    handled = 0

    for raw_line in src:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            dst.write(json.dumps(resp) + "\n")
            dst.flush()
            continue

        # Notifications carry no id and expect no reply
        if "id" not in msg:
            handled += 1
            continue
        resp = gateway.handle_jsonrpc_message(msg)
        dst.write(json.dumps(resp) + "\n")
        dst.flush()
        handled += 1
    return handled


def handle_streamable_http_request(
    gateway: G1MCPGateway,
    method: str,
    path: str,
    body_bytes: bytes = b"",
    expected_path: str = "/mcp",
) -> Tuple[int, Dict[str, str], bytes]:
    """Pure HTTP handler for MCP streamable-http (easy to test without opening sockets)."""
    clean_path = path.split("?", 1)[0]
    headers = {"Content-Type": "application/json"}

    if method.upper() == "GET" and clean_path == "/health":
        payload = {
            "status": "ok",
            "server": gateway.server_name,
            "tools_count": len(gateway.list_tools()),
            "resources_count": len(gateway.list_resources()),
        }
        return 200, headers, json.dumps(payload).encode("utf-8")

    if clean_path != expected_path:
        return (
            404,
            headers,
            json.dumps({"error": f"Unknown path {clean_path!r}; expected {expected_path!r}."}).encode("utf-8"),
        )

    if method.upper() != "POST":
        return (
            405,
            headers,
            json.dumps({"error": f"Unsupported method {method!r}; use POST."}).encode("utf-8"),
        )

    try:
        msg = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        err = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Invalid JSON body: {exc}"},
        }
        return 400, headers, json.dumps(err).encode("utf-8")

    resp = gateway.handle_jsonrpc_message(msg)
    return 200, headers, json.dumps(resp).encode("utf-8")


def serve_streamable_http(
    gateway: G1MCPGateway,
    host: str = "0.0.0.0",
    port: int = 8765,
    path: str = "/mcp",
) -> None:  # pragma: no cover - requires network socket bind
    """Serve MCP over HTTP using stdlib ThreadingHTTPServer."""

    class _Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, hdrs: Dict[str, str], body: bytes) -> None:
            self.send_response(code)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            code, hdrs, body = handle_streamable_http_request(
                gateway, "GET", self.path, expected_path=path
            )
            self._send(code, hdrs, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            code, hdrs, body = handle_streamable_http_request(
                gateway, "POST", self.path, body_bytes=raw, expected_path=path
            )
            self._send(code, hdrs, body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
