"""Unit tests for Phase 3 SkillLibrary, MCP dual transports, multi-S2, and HeadlessOrchestrator."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.harness import ATOMIC_PRIMITIVE_NAMES, G1HarnessAPI
from roboticx_sim_harness.core.skill_library import SkillLibrary, SymbolicSkill
from roboticx_sim_harness.mcp_server import (
    G1MCPGateway,
    handle_streamable_http_request,
    run_stdio_jsonrpc_loop,
)
from roboticx_sim_harness.runtime import (
    EpisodeReplayLog,
    HeadlessOrchestrator,
    InProcessMCPClient,
    S2Response,
    S2ToolCall,
    ScriptedS2Backend,
    StdioMCPClient,
    create_s2_backend,
)


class TestPhase3MCPAndRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = G1MCPGateway(harness=G1HarnessAPI())

    def test_skill_library_crud_retrieve_and_persist(self) -> None:
        lib = SkillLibrary.with_default_skills()
        self.assertGreaterEqual(len(lib.list_all()), 3)
        hits = lib.retrieve(error_code="VISUAL_OCCLUSION_AND_TILT_RISK", top_k=1)
        self.assertEqual(hits[0].skill_id, "occlusion_active_inspect")

        lib.add_or_update(
            SymbolicSkill(
                skill_id="custom_drawer_tip",
                title="Drawer retry",
                task_tags=["drawer"],
                trigger_error_codes=["FORCE_GUARD_TRIGGERED"],
                failure_pattern="drawer stuck",
                diagnosis="misaligned pull axis",
                fix_strategy="align pull axis with -x",
            )
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "skills.json"
            lib.save_json(p)
            reloaded = SkillLibrary.load_json(p)
            self.assertIsNotNone(reloaded.get("custom_drawer_tip"))

    def test_gateway_16_tools_2_resources_and_errors(self) -> None:
        tools = self.gateway.list_tools()
        self.assertEqual(len(tools), 16)
        self.assertEqual(set(t["name"] for t in tools), set(ATOMIC_PRIMITIVE_NAMES))

        resources = self.gateway.list_resources()
        self.assertEqual(
            {r["uri"] for r in resources},
            {"g1://embodiment/specs", "g1://skills/active"},
        )
        specs = self.gateway.read_resource("g1://embodiment/specs")
        self.assertEqual(specs["arm_sdk_weight_index"], 29)
        skills = self.gateway.read_resource("g1://skills/active")
        self.assertIn("symbolic_skills", skills)
        self.assertIn("learned_s1_skills", skills)

        err_resp = self.gateway.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "no_such_tool"}}
        )
        self.assertIn("error", err_resp)

    def test_stdio_and_streamable_http_handlers(self) -> None:
        in_buf = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
        )
        out_buf = io.StringIO()
        handled = run_stdio_jsonrpc_loop(self.gateway, in_stream=in_buf, out_stream=out_buf)
        self.assertEqual(handled, 2)
        lines = [json.loads(l) for l in out_buf.getvalue().splitlines() if l.strip()]
        self.assertEqual(len(lines[1]["result"]["tools"]), 16)

        code_h, _, _ = handle_streamable_http_request(self.gateway, "GET", "/health")
        self.assertEqual(code_h, 200)
        code_404, _, _ = handle_streamable_http_request(self.gateway, "POST", "/wrong")
        self.assertEqual(code_404, 404)
        code_ok, _, body = handle_streamable_http_request(
            self.gateway,
            "POST",
            "/mcp",
            body_bytes=json.dumps(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_robot_state", "arguments": {}}}
            ).encode("utf-8"),
        )
        self.assertEqual(code_ok, 200)
        parsed = json.loads(body.decode("utf-8"))
        self.assertTrue(parsed["result"]["structuredContent"]["s0_wbc_active"])

    def test_stdio_mcp_client_real_subprocess(self) -> None:
        repo_root = get_repo_root()
        server_script = str(repo_root / "scripts/phase3/run_mcp_server.py")
        with StdioMCPClient(
            command=[sys.executable, server_script, "--transport", "stdio", "--no-fastmcp"],
            cwd=repo_root,
            env={"PYTHONPATH": str(repo_root / "src")},
        ) as client:
            tools = client.list_tools()
            self.assertEqual(len(tools), 16)
            state = client.call_tool("get_robot_state", {})
            self.assertTrue(state["s0_wbc_active"])
            specs = client.read_resource("g1://embodiment/specs")
            self.assertEqual(specs["embodiment"], "unitree_g1_29dof")

    def test_multi_backend_s2_vision_adaptation(self) -> None:
        tools = self.gateway.list_tools()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "name": "scan_environment", "tool_call_id": "t1", "content": "ok", "images": {"head_rgbd": "AAAA"}},
        ]
        ds = create_s2_backend("deepseek")
        oa = create_s2_backend("openai")
        lv = create_s2_backend("local_vllm")
        self.assertIsInstance(ds.build_request_payload(msgs, tools)["messages"][1]["content"], str)  # type: ignore[attr-defined]
        self.assertIsInstance(oa.build_request_payload(msgs, tools)["messages"][1]["content"], list)  # type: ignore[attr-defined]
        self.assertIsInstance(lv.build_request_payload(msgs, tools)["messages"][1]["content"], list)  # type: ignore[attr-defined]

    def test_orchestrator_prunes_images_and_supports_human_takeover(self) -> None:
        gw = G1MCPGateway(
            harness=G1HarnessAPI(max_history_image_steps=3),
            image_hook=lambda tool, args: {"head_rgbd": "B" * 4096},
        )
        client = InProcessMCPClient(gw)

        def _policy(turn: int, messages: list, tools: list) -> S2Response:
            del messages, tools
            return S2Response(
                content=f"turn {turn}",
                tool_calls=[S2ToolCall(call_id=f"c_{turn}", name="get_robot_state", arguments={})],
            )

        orch = HeadlessOrchestrator(client, ScriptedS2Backend(_policy), max_history_image_steps=3)
        log = orch.run_episode("test takeover", max_steps=10, human_takeover_predicate=lambda s: s.step_index == 5)
        self.assertTrue(log.human_takeover_triggered)
        self.assertEqual(log.steps_completed, 5)
        self.assertEqual(log.retained_image_steps, 3)
        self.assertEqual(log.pruned_image_steps, 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "replay.jsonl"
            log.save_jsonl(p)
            reloaded = EpisodeReplayLog.load_jsonl(p)
            self.assertEqual(reloaded.steps_completed, 5)


if __name__ == "__main__":
    unittest.main()
