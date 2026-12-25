#!/usr/bin/env python3
"""Launch the G1 Harness MCP Server over stdio or streamable-http."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge  # noqa: E402
from roboticx_sim_harness.config import MCPServerConfig, load_harness_config  # noqa: E402
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.mcp_server import G1MCPGateway, run_mcp_server  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport", choices=["stdio", "streamable-http"], default="stdio"
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--path", default=None)
    parser.add_argument(
        "--backend", choices=["sim_mujoco", "sim_isaaclab", "real_g1"], default="sim_mujoco"
    )
    parser.add_argument(
        "--no-fastmcp",
        action="store_true",
        help="Force built-in stdlib JSON-RPC 2.0 transport instead of FastMCP.",
    )
    args = parser.parse_args()

    full_cfg = load_harness_config(backend=args.backend, mcp_transport=args.transport)
    mcp_cfg = MCPServerConfig(
        transport=args.transport,
        server_name=full_cfg.mcp.server_name,
        host=args.host or full_cfg.mcp.host,
        port=args.port or full_cfg.mcp.port,
        path=args.path or full_cfg.mcp.path,
        max_history_image_steps=full_cfg.mcp.max_history_image_steps,
        enable_skill_resources=full_cfg.mcp.enable_skill_resources,
    )
    bridge = UnitreeDDSBridge(
        mode=full_cfg.backend.mode,
        domain_id=full_cfg.backend.dds.domain_id,
        network_interface=full_cfg.backend.dds.network_interface,
        control_hz=full_cfg.backend.dds.control_hz,
    )
    harness = G1HarnessAPI(
        dds_bridge=bridge,
        max_history_image_steps=mcp_cfg.max_history_image_steps,
    )
    gateway = G1MCPGateway(
        harness=harness,
        server_name=mcp_cfg.server_name,
        max_history_image_steps=mcp_cfg.max_history_image_steps,
    )
    run_mcp_server(gateway, mcp_cfg, prefer_fastmcp=not args.no_fastmcp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
