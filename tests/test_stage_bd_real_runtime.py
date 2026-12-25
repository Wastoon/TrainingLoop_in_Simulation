"""Unit tests for Stage B (MuJoCo tabletop + RGB-D + NL CLI) & Stage D (unitree_sdk2py + Inspire)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from roboticx_sim_harness.backends import (
    INSPIRE_FINGER_NAMES,
    InspireHandDriver,
    MuJoCoInteractiveSimEnv,
    PhysicalAndVLMTaskJudge,
)
from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.config import get_repo_root, load_harness_config
from roboticx_sim_harness.core.g1_specs import (
    ALL_G1_29DOF_JOINTS,
    LEG_JOINT_NAMES,
    UPPER_BODY_JOINT_NAMES,
)
from roboticx_sim_harness.runtime import (
    EpisodeReplayLog,
    S2Response,
    ScriptedS2Backend,
    create_s2_backend,
)


class _FakeUnitreeSDKTransport:
    """Fake SDK2 DDS transport verifying real publish loops without CycloneDDS."""

    def __init__(self) -> None:
        self.q = [0.0] * len(ALL_G1_29DOF_JOINTS)
        self.dq = [0.0] * len(ALL_G1_29DOF_JOINTS)
        self.tau = [0.0] * len(ALL_G1_29DOF_JOINTS)
        self.arm_cmds = []
        self.loco_moves = []
        self.height_deltas = []
        self.inspire_cmds = []
        self.inspire_state = {"q": [1.0] * 12, "force": [0.0] * 12}

    def read_lowstate(self):
        return {
            "timestamp_s": 0.0,
            "q_array": list(self.q),
            "dq_array": list(self.dq),
            "tau_array": list(self.tau),
            "pelvis_rpy": (0.01, -0.01, 0.0),
        }

    def publish_arm_sdk(self, q_target_by_index, kp_by_index, kd_by_index, weight) -> None:
        self.arm_cmds.append(
            {
                "q": dict(q_target_by_index),
                "kp": dict(kp_by_index),
                "kd": dict(kd_by_index),
                "weight": weight,
            }
        )
        # Verify zero leg indices written (0..11)
        assert not any(idx in range(12) for idx in q_target_by_index)
        for idx, val in q_target_by_index.items():
            self.q[idx] = val

    def loco_move(self, vx: float, vy: float, vyaw: float) -> None:
        self.loco_moves.append((vx, vy, vyaw))

    def loco_set_height_delta(self, delta_m: float) -> None:
        self.height_deltas.append(delta_m)

    def publish_inspire_cmd(self, q_targets_12, topic: str) -> None:
        self.inspire_cmds.append((topic, list(q_targets_12)))
        self.inspire_state["q"] = list(q_targets_12)
        self.inspire_state["force"] = [1.5 if v < 0.5 else 0.0 for v in q_targets_12]

    def read_inspire_state(self, topic: str):
        del topic
        return dict(self.inspire_state)


class TestStageBDRealRuntime(unittest.TestCase):
    def test_inspire_hand_driver_presets_and_12dof_layout(self) -> None:
        fake = _FakeUnitreeSDKTransport()
        driver = InspireHandDriver(mode="real_g1", sdk_transport=fake)
        self.assertEqual(len(INSPIRE_FINGER_NAMES), 6)

        for preset in ("open", "close", "pinch", "power_grasp", "point", "hook"):
            fb = driver.command_preset("right", preset=preset, torque_limit_nm=4.0)  # type: ignore[arg-type]
            self.assertEqual(fb.preset, preset)
        self.assertEqual(len(fake.inspire_cmds), 6)
        self.assertEqual(fake.inspire_cmds[0][0], "rt/inspire/cmd")
        self.assertEqual(len(fake.inspire_cmds[0][1]), 12)

        fb_grasp = driver.command_preset("left", preset="power_grasp", torque_limit_nm=20.0)
        self.assertEqual(fb_grasp.torque_limit_nm, 10.0)
        self.assertTrue(fb_grasp.is_in_contact)

    def test_real_dds_publish_loop_via_fake_sdk_transport(self) -> None:
        fake = _FakeUnitreeSDKTransport()
        bridge = UnitreeDDSBridge(mode="real_g1", sdk_transport=fake)
        target = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
        target["right_shoulder_pitch_joint"] = -0.35
        target["right_elbow_joint"] = 0.55

        metrics = bridge.send_upper_body_target(target, duration_s=0.4, control_hz=50.0, target_weight=1.0)
        self.assertGreater(len(fake.arm_cmds), 0)
        self.assertLess(metrics["final_max_error_rad"], 1e-6)
        # Ensure S0 leg joints stayed strictly zero and were never commanded
        low = bridge.get_lowstate()
        self.assertTrue(all(low["leg_q"][n] == 0.0 for n in LEG_JOINT_NAMES))

        bridge.walk_relative_s0(dx_m=0.3, dy_m=0.0, dyaw_rad=0.1)
        bridge.set_torso_height_delta_s0(-0.06)
        self.assertEqual(len(fake.loco_moves), 1)
        self.assertEqual(fake.height_deltas, [-0.06])

        hand_fb = bridge.set_hand("right", preset="power_grasp")
        self.assertEqual(hand_fb.preset, "power_grasp")
        self.assertEqual(len(fake.inspire_cmds), 1)

    def test_tabletop_mjcf_xml_and_interactive_env(self) -> None:
        xml_path = get_repo_root() / "assets/g1_29dof/mjcf/g1_29dof_tabletop_scene.xml"
        root = ET.parse(str(xml_path)).getroot()
        cams = {el.attrib["name"] for el in root.iter("camera") if "name" in el.attrib}
        joints = {
            el.attrib["name"]
            for tag in ("joint", "freejoint")
            for el in root.iter(tag)
            if "name" in el.attrib
        }
        self.assertEqual(cams, {"head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"})
        self.assertIn("drawer_slide_joint", joints)
        self.assertIn("cabinet_door_hinge", joints)
        self.assertIn("mug_01_joint", joints)

        env = MuJoCoInteractiveSimEnv(prefer_mujoco=False, render_width=160, render_height=120)
        frame = env.capture_frame("head_rgbd", {n: 0.0 for n in UPPER_BODY_JOINT_NAMES})
        self.assertEqual(frame.rgb.shape, (120, 160, 3))
        self.assertEqual(frame.depth_m.shape, (120, 160))

        # Test physical judge + VLM fallback judge
        env.set_mock_deltas(mug_lifted_m=0.08)
        replay = EpisodeReplayLog(task_prompt="lift mug", model_provider="scripted", model_name="test")
        judge_phys = PhysicalAndVLMTaskJudge(sim_env=env)
        res_ok = judge_phys.evaluate("Lift the ceramic mug", replay)
        self.assertTrue(res_ok.success)

        vlm_mock = ScriptedS2Backend(
            lambda t, m, tools: S2Response(content=json.dumps({"success": True, "score": 0.9, "reason": "VLM verified"}))
        )
        judge_vlm = PhysicalAndVLMTaskJudge(sim_env=env, vlm_backend=vlm_mock)
        res_vlm = judge_vlm.evaluate("Arrange items neatly", replay)
        self.assertTrue(res_vlm.success)
        self.assertIn("VLM", res_vlm.reason)

    def test_all_four_s2_backends_and_env_overrides(self) -> None:
        for provider in ("local_vllm", "deepseek", "openai", "openai_internal"):
            cfg = load_harness_config(backend="sim_mujoco", s2_model=provider)
            self.assertEqual(cfg.s2_model.provider, provider)
            self.assertEqual(cfg.backend.dds.hand_type, "inspire_5finger")

        with patch.dict(
            os.environ,
            {
                "LOCAL_VLLM_BASE_URL": "http://example-vllm:9000/v1",
                "LOCAL_VLLM_MODEL": "Qwen/Qwen2.5-VL-32B-Instruct",
                "OPENAI_INTERNAL_BASE_URL": "http://example-internal:8088/v1",
                "OPENAI_INTERNAL_MODEL": "corp-vlm-v2",
            },
        ):
            lv = create_s2_backend("local_vllm")
            oi = create_s2_backend("openai_internal")
            self.assertEqual(lv.base_url, "http://example-vllm:9000/v1")  # type: ignore[attr-defined]
            self.assertEqual(lv.model, "Qwen/Qwen2.5-VL-32B-Instruct")
            self.assertEqual(oi.base_url, "http://example-internal:8088/v1")  # type: ignore[attr-defined]
            self.assertEqual(oi.model, "corp-vlm-v2")

    def test_run_nl_task_cli_end_to_end(self) -> None:
        repo_root = get_repo_root()
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts/run_nl_task.py"),
                    "--task",
                    "Locate and inspect the occluded ceramic mug",
                    "--s2-backend",
                    "scripted",
                    "--sim-backend",
                    "mock",
                    "--output-dir",
                    tmpdir,
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out["hand_type"], "inspire_5finger")
            self.assertGreater(out["steps_completed"], 0)
            self.assertTrue((Path(tmpdir) / "replay.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "skill_library.json").exists())


    def test_vlm_png_encoding_fallback_tool_calls_and_recovery(self) -> None:
        import base64
        import importlib.util

        from roboticx_sim_harness.core.harness import G1HarnessAPI
        from roboticx_sim_harness.mcp_server import G1MCPGateway
        from roboticx_sim_harness.runtime import (
            HeadlessOrchestrator,
            InProcessMCPClient,
            S2ToolCall,
        )
        from roboticx_sim_harness.runtime.s2_client import (
            _adapt_messages_split_tool_images,
            _parse_fallback_tool_calls,
        )

        # 1. Load run_nl_task.py helper and verify genuine PNG encoding
        spec = importlib.util.spec_from_file_location(
            "run_nl_task_mod", str(get_repo_root() / "scripts/run_nl_task.py")
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rgb = np.zeros((16, 24, 3), dtype=np.uint8)
        rgb[:, :, 0] = 200
        png_bytes = base64.b64decode(mod.encode_rgb_to_png_base64(rgb))
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        # 2. Fallback tool-call parsing (<tool_call> and fenced JSON)
        c1 = _parse_fallback_tool_calls(
            '<tool_call>{"name": "scan_environment", "arguments": {"camera_ids": ["head_rgbd"]}}</tool_call>'
        )
        self.assertEqual(len(c1), 1)
        self.assertEqual(c1[0].name, "scan_environment")
        c2 = _parse_fallback_tool_calls(
            '```json\n{"name": "get_robot_state", "arguments": {}}\n```'
        )
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0].name, "get_robot_state")
        c3 = _parse_fallback_tool_calls(
            'I see a robot and a paper bag. <tool_call>{"name": "run_s1_skill", "arguments": {"skill_name": "dexgrasp_v7_pick_lift", "target_object_id": "am134_38_paper_bag_001"}}'
        )
        self.assertEqual(len(c3), 1)
        self.assertEqual(c3[0].name, "run_s1_skill")
        self.assertEqual(c3[0].arguments["target_object_id"], "am134_38_paper_bag_001")

        # 3. Split tool-image adaptation keeps role='tool' content strictly str
        adapted = _adapt_messages_split_tool_images(
            [
                {
                    "role": "tool",
                    "name": "scan_environment",
                    "tool_call_id": "t1",
                    "content": '{"status":"SUCCESS"}',
                    "images": {"head_rgbd": "AAAA"},
                }
            ],
            supports_vision=True,
        )
        self.assertEqual(len(adapted), 2)
        self.assertEqual(adapted[0]["role"], "tool")
        self.assertIsInstance(adapted[0]["content"], str)
        self.assertEqual(adapted[1]["role"], "user")
        self.assertIsInstance(adapted[1]["content"], list)

        # 4. Orchestrator recovers cleanly from invalid tool call
        gw = G1MCPGateway(harness=G1HarnessAPI())
        client = InProcessMCPClient(gw)

        def _recover_policy(turn: int, messages, tools):
            del messages, tools
            if turn == 0:
                return S2Response(
                    content="bad call",
                    tool_calls=[S2ToolCall(call_id="b1", name="nonexistent_tool", arguments={})],
                )
            if turn == 1:
                return S2Response(
                    content="recover",
                    tool_calls=[S2ToolCall(call_id="g1", name="get_robot_state", arguments={})],
                )
            return S2Response(content="done", tool_calls=[])

        orch = HeadlessOrchestrator(client, ScriptedS2Backend(_recover_policy))
        log = orch.run_episode("test recovery", max_steps=4)
        self.assertEqual(log.steps[0].error_code, "INVALID_TOOL_CALL")
        self.assertEqual(log.steps[1].tool_name, "get_robot_state")
        self.assertEqual(log.finished_reason, "stop")

        # 5. LOCAL_VLLM_PROMPT_TOOLS injects catalog into system, rewrites tool->user, omits tools key
        with patch.dict(
            os.environ,
            {"LOCAL_VLLM_PROMPT_TOOLS": "1", "LOCAL_VLLM_SUPPORTS_VISION": "0"},
        ):
            pt_client = create_s2_backend("local_vllm")
            payload = pt_client.build_request_payload(  # type: ignore[attr-defined]
                [
                    {"role": "system", "content": "sys"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "scan_environment", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "name": "scan_environment",
                        "tool_call_id": "c1",
                        "content": '{"status":"SUCCESS"}',
                    },
                ],
                gw.list_tools(),
            )
            self.assertNotIn("tools", payload)
            self.assertIn("<tool_call>", payload["messages"][0]["content"])
            self.assertIn("scan_environment", payload["messages"][0]["content"])
            self.assertIn("<tool_call>", payload["messages"][1]["content"])
            self.assertEqual(payload["messages"][2]["role"], "user")
            self.assertIn("Tool 'scan_environment' returned:", payload["messages"][2]["content"])
            self.assertLessEqual(payload["max_tokens"], 512)

    def test_gateway_dict_and_list_coordinate_coercion(self) -> None:
        from roboticx_sim_harness.core.harness import G1HarnessAPI
        from roboticx_sim_harness.mcp_server import G1MCPGateway

        gw = G1MCPGateway(harness=G1HarnessAPI())
        # VLM often passes {"x":..., "y":..., "z":...} dict instead of [x, y, z] list
        res_inspect = gw.call_tool(
            "move_arm_to_inspect",
            {
                "arm": "left",
                "target_point_pelvis": {"x": 0.42, "y": 0.14, "z": 0.18},
                "distance_m": 0.20,
                "duration_s": 0.2,
                "avoid_obstacles": False,
            },
        )
        self.assertIn(res_inspect["status"], ("SUCCESS", "BLOCKED", "FAILED", "PARTIAL"))
        self.assertNotEqual(res_inspect["error_code"], "INVALID_TOOL_CALL")

        # move_eef accepts [x, y, z] list as well as Pose6D dict
        res_eef = gw.call_tool(
            "move_eef",
            {
                "arm": "left",
                "target_pose": [0.32, 0.15, 0.18],
                "duration_s": 0.2,
                "avoid_obstacles": False,
            },
        )
        self.assertIn(res_eef["status"], ("SUCCESS", "BLOCKED", "FAILED"))
        self.assertNotEqual(res_eef["error_code"], "INVALID_TOOL_CALL")


if __name__ == "__main__":
    unittest.main()
