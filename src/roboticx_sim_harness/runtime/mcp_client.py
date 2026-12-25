"""Unified MCP clients supporting in-process, stdio subprocess, and streamable-http."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Union
import urllib.request

from roboticx_sim_harness.mcp_server.gateway import G1MCPGateway


class HarnessMCPClient(Protocol):
    """Unified client interface for talking to the G1 MCP Server."""

    def list_tools(self) -> List[Dict[str, Any]]:
        ...

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        ...

    def list_resources(self) -> List[Dict[str, Any]]:
        ...

    def read_resource(self, uri: str) -> Dict[str, Any]:
        ...


class InProcessMCPClient:
    """Exercises full MCP JSON-RPC 2.0 framing directly against ``G1MCPGateway``."""

    def __init__(self, gateway: G1MCPGateway) -> None:
        self.gateway = gateway
        self._next_id = 0

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._next_id += 1
        resp = self.gateway.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        )
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        return resp["result"]

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._rpc("tools/list")["tools"]

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        return res["structuredContent"]

    def list_resources(self) -> List[Dict[str, Any]]:
        return self._rpc("resources/list")["resources"]

    def read_resource(self, uri: str) -> Dict[str, Any]:
        contents = self._rpc("resources/read", {"uri": uri})["contents"]
        return json.loads(contents[0]["text"])


class StdioMCPClient:
    """Subprocess MCP client speaking newline-delimited JSON-RPC 2.0 over stdio."""

    def __init__(
        self,
        command: Sequence[str],
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.command = list(command)
        self.cwd = str(cwd) if cwd is not None else None
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        self._env = merged_env
        self._proc: Optional[subprocess.Popen] = None  # type: ignore[type-arg]
        self._next_id = 0

    def start(self) -> "StdioMCPClient":
        if self._proc is None:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self.cwd,
                env=self._env,
            )
            self._rpc("initialize", {"clientInfo": {"name": "roboticx-stdio-client"}})
        return self

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> "StdioMCPClient":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("StdioMCPClient is not started; call start() or use context manager.")
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"MCP stdio server closed unexpectedly. stderr={stderr_out!r}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        return resp["result"]

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._rpc("tools/list")["tools"]

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        return res["structuredContent"]

    def list_resources(self) -> List[Dict[str, Any]]:
        return self._rpc("resources/list")["resources"]

    def read_resource(self, uri: str) -> Dict[str, Any]:
        contents = self._rpc("resources/read", {"uri": uri})["contents"]
        return json.loads(contents[0]["text"])


class StreamableHTTPMCPClient:
    """Remote GPU MCP client speaking JSON-RPC 2.0 over streamable-http POST."""

    def __init__(
        self,
        base_url: str,
        path: str = "/mcp",
        timeout_s: float = 30.0,
    ) -> None:
        self.url = base_url.rstrip("/") + "/" + path.lstrip("/")
        self.timeout_s = float(timeout_s)
        self._next_id = 0

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._next_id += 1
        body = json.dumps(
            {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"MCP HTTP error on {method}: {data['error']}")
        return data["result"]

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._rpc("tools/list")["tools"]

    def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        return res["structuredContent"]

    def list_resources(self) -> List[Dict[str, Any]]:
        return self._rpc("resources/list")["resources"]

    def read_resource(self, uri: str) -> Dict[str, Any]:
        contents = self._rpc("resources/read", {"uri": uri})["contents"]
        return json.loads(contents[0]["text"])
