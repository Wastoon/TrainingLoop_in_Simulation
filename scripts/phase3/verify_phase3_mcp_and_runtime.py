#!/usr/bin/env python3
"""Quantitative Phase 3 MCP Gateway & Dual Runtime verifier (20-step horizon)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.core.harness import ATOMIC_PRIMITIVE_NAMES, G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.perception_stub import (  # noqa: E402
    SceneObjectRecord,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.schemas import Pose6D  # noqa: E402
from roboticx_sim_harness.mcp_server import (  # noqa: E402
    G1MCPGateway,
    handle_streamable_http_request,
    run_stdio_jsonrpc_loop,
)
from roboticx_sim_harness.runtime import (  # noqa: E402
    EpisodeReplayLog,
    HeadlessOrchestrator,
    InProcessMCPClient,
    S2Response,
    S2ToolCall,
    ScriptedS2Backend,
    create_s2_backend,
)


def _make_gateway_with_images(img_kb: int = 24) -> G1MCPGateway:
    provider = SimScenePerceptionProvider(
        objects=[
            SceneObjectRecord(
                object_id="mug_01",
                label="ceramic mug",
                pose_pelvis=Pose6D(x=0.48, y=0.14, z=0.22),
                occlusion_ratio=0.65,
                pose_uncertainty_m=0.04,
            ),
            SceneObjectRecord(
                object_id="drawer_01",
                label="drawer handle",
                pose_pelvis=Pose6D(x=0.46, y=-0.12, z=0.24),
                occlusion_ratio=0.10,
                pose_uncertainty_m=0.006,
                hinge_pivot_pelvis=(0.46, -0.30, 0.24),
                hinge_axis_pelvis=(0.0, 0.0, 1.0),
            ),
        ]
    )
    harness = G1HarnessAPI(perception_provider=provider, max_history_image_steps=3)
    fake_b64 = "A" * (img_kb * 1024)
    return G1MCPGateway(
        harness=harness,
        image_hook=lambda tool, args: {"head_rgbd": fake_b64, "left_wrist_rgbd": fake_b64},
    )


def check_mcp_dual_transports() -> dict:
    gw = _make_gateway_with_images(img_kb=1)

    # stdio JSON-RPC round-trip
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "g1://embodiment/specs"}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "g1://skills/active"}},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out_buf = io.StringIO()
    handled = run_stdio_jsonrpc_loop(gw, in_stream=in_buf, out_stream=out_buf)
    resps = [json.loads(l) for l in out_buf.getvalue().splitlines() if l.strip()]
    tool_names = [t["name"] for t in resps[1]["result"]["tools"]]
    res_uris = [r["uri"] for r in resps[2]["result"]["resources"]]

    # streamable-http round-trip
    hc_code, _, hc_body = handle_streamable_http_request(gw, "GET", "/health")
    http_code, _, http_body = handle_streamable_http_request(
        gw,
        "POST",
        "/mcp",
        body_bytes=json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}).encode("utf-8"),
    )
    http_tools = json.loads(http_body.decode("utf-8"))["result"]["tools"]
    ok = (
        handled == 5
        and len(tool_names) == 16
        and set(tool_names) == set(ATOMIC_PRIMITIVE_NAMES)
        and set(res_uris) == {"g1://embodiment/specs", "g1://skills/active"}
        and hc_code == 200
        and http_code == 200
        and len(http_tools) == 16
    )
    return {
        "tools_count": len(tool_names),
        "resources": res_uris,
        "stdio_handled": handled,
        "http_health_code": hc_code,
        "http_tools_count": len(http_tools),
        "passed": ok,
    }


def check_deepseek_config_and_multi_s2() -> dict:
    cfg_path = REPO_ROOT / "configs/mcp/deepseek_harness_mcp.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers = cfg.get("mcpServers", {})
    has_stdio = servers.get("g1-harness-local-stdio", {}).get("transport") == "stdio"
    has_http = servers.get("g1-harness-remote-http", {}).get("transport") == "streamable-http"

    tools = _make_gateway_with_images(img_kb=1).list_tools()
    sample_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "name": "scan_environment", "tool_call_id": "c1", "content": "ok", "images": {"head_rgbd": "AAAA"}},
    ]
    vision_flags = {}
    for provider in ("deepseek", "openai", "local_vllm"):
        client = create_s2_backend(provider=provider)
        payload = client.build_request_payload(sample_msgs, tools)  # type: ignore[attr-defined]
        tool_content = payload["messages"][1]["content"]
        vision_flags[provider] = isinstance(tool_content, list)

    ok = (
        has_stdio
        and has_http
        and vision_flags["deepseek"] is False
        and vision_flags["openai"] is True
        and vision_flags["local_vllm"] is True
    )
    return {
        "deepseek_harness_has_stdio": has_stdio,
        "deepseek_harness_has_http": has_http,
        "s2_vision_mode": vision_flags,
        "passed": ok,
    }


def check_20_step_long_horizon_no_overflow() -> dict:
    gw = _make_gateway_with_images(img_kb=24)  # ~48 KB image payload per step
    client = InProcessMCPClient(gw)

    sequence = [
        ("scan_environment", {}),
        ("locate_object_3d", {"object_query": "mug_01"}),
        ("move_arm_to_inspect", {"arm": "left", "target_point_pelvis": [0.42, 0.14, 0.22], "distance_m": 0.20, "avoid_obstacles": False}),
        ("locate_object_3d", {"object_query": "mug_01", "prefer_cameras": ["left_wrist_rgbd", "head_rgbd"]}),
        ("detect_affordance", {"object_id": "mug_01", "task_hint": "grasp"}),
        ("walk_relative", {"dx_m": 0.08, "dy_m": 0.0}),
        ("adjust_torso", {"waist_yaw_rad": 0.05, "torso_height_delta_m": -0.04}),
        ("set_hand", {"arm": "left", "preset": "open"}),
        ("move_eef", {"arm": "left", "target_pose": {"x": 0.34, "y": 0.16, "z": 0.22}}),
        ("set_hand", {"arm": "left", "preset": "power_grasp", "torque_limit_nm": 4.0}),
        ("move_along_axis", {"arm": "left", "axis": "+z", "distance_m": 0.05}),
        ("release_and_retract", {"arm": "left", "retract_distance_m": 0.04, "retract_axis": "-x"}),
        ("detect_affordance", {"object_id": "drawer_01", "task_hint": "open"}),
        ("move_eef", {"arm": "right", "target_pose": {"x": 0.32, "y": -0.15, "z": 0.22}}),
        ("follow_arc_motion", {"arm": "right", "pivot_point_pelvis": [0.32, -0.32, 0.22], "axis_direction": "+z", "angle_rad": 0.25, "num_steps": 6}),
        ("set_hand", {"arm": "right", "preset": "open"}),
        ("run_s1_skill", {"skill_name": "mock_reach_ready"}),
        ("get_robot_state", {}),
        ("scan_environment", {}),
        ("get_robot_state", {}),
    ]
    assert len(sequence) == 20

    def _policy(turn: int, messages: list, tools: list) -> S2Response:
        del messages, tools
        name, args = sequence[turn]
        return S2Response(
            content=f"step {turn + 1}: {name}",
            tool_calls=[S2ToolCall(call_id=f"call_{turn + 1}", name=name, arguments=args)],
        )

    orchestrator = HeadlessOrchestrator(
        mcp_client=client,
        s2_backend=ScriptedS2Backend(_policy),
        max_history_image_steps=3,
    )
    log = orchestrator.run_episode(
        task_prompt="Explore scene, resolve occlusion, grasp mug, open drawer, verify state.",
        max_steps=20,
        max_context_tokens=64000,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        replay_path = Path(tmpdir) / "episode_20steps.jsonl"
        log.save_jsonl(replay_path)
        reloaded = EpisodeReplayLog.load_jsonl(replay_path)
        replay_ok = reloaded.steps_completed == 20 and len(reloaded.steps) == 20

    ratio = log.peak_context_tokens / max(1, log.naive_unpruned_tokens)
    ok = (
        log.steps_completed == 20
        and log.finished_reason != "context_overflow"
        and log.retained_image_steps <= 3
        and log.pruned_image_steps >= 17
        and ratio < 0.30
        and replay_ok
    )
    return {
        "steps_completed": log.steps_completed,
        "finished_reason": log.finished_reason,
        "retained_image_steps": log.retained_image_steps,
        "pruned_image_steps": log.pruned_image_steps,
        "peak_context_tokens": log.peak_context_tokens,
        "naive_unpruned_tokens": log.naive_unpruned_tokens,
        "compression_ratio": round(ratio, 4),
        "replay_jsonl_roundtrip": replay_ok,
        "passed": ok,
    }


def main() -> int:
    mcp_res = check_mcp_dual_transports()
    s2_res = check_deepseek_config_and_multi_s2()
    horizon_res = check_20_step_long_horizon_no_overflow()
    overall = bool(mcp_res["passed"]) and bool(s2_res["passed"]) and bool(horizon_res["passed"])
    report = {
        "mcp_dual_transports": mcp_res,
        "deepseek_config_and_multi_s2": s2_res,
        "horizon_20_steps_context_window": horizon_res,
        "overall_passed": overall,
    }
    print(json.dumps(report, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
