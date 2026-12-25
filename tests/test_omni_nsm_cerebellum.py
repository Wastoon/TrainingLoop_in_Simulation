"""Unit tests for Omni-NSM v7, DexGraspAnything-Inspire, and Omni-NSM v6.1 integration."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends import (  # noqa: E402
    DexGraspV7PickLiftSkill,
    MuJoCoInteractiveSimEnv,
    OmniNSMv641DoFSkill,
    OmniNSMv7S0Controller,
    PhysicalAndVLMTaskJudge,
    TrueContactInspireSceneRunner,
    run_real_g1_preflight,
)
from roboticx_sim_harness.config import load_harness_config  # noqa: E402
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.s1_registry import S1SkillRegistry  # noqa: E402
from roboticx_sim_harness.core.schemas import ErrorCode, ExecutionStatus  # noqa: E402
from roboticx_sim_harness.runtime.orchestrator import EpisodeReplayLog  # noqa: E402


class _FakeDynEnv:
    def __init__(self, deltas: dict) -> None:
        self._deltas = dict(deltas)

    def get_physical_deltas(self) -> dict:
        return dict(self._deltas)


class TestOmniNSMCerebellum(unittest.TestCase):
    def test_five_backend_config_preflight_parity(self) -> None:
        cfg = load_harness_config(backend="sim_mujoco_inspire_v7")
        self.assertEqual(cfg.backend.backend, "sim_mujoco_inspire_v7")
        self.assertTrue(cfg.backend.s0_wbc.s0_controls_waist)
        self.assertEqual(cfg.backend.s0_wbc.policy_name, "omni_nsm_v7_15dof_moe")
        self.assertEqual(cfg.backend.dds.hand_type, "inspire_5finger")
        self.assertEqual(cfg.backend.dds.control_hz, 50.0)
        self.assertEqual(cfg.backend.s0_wbc.v7_onnx_env, "OMNI_NSM_V7_ONNX")
        self.assertEqual(cfg.backend.s0_wbc.v6_41dof_onnx_env, "OMNI_NSM_V6_41DOF_ONNX")

        report = run_real_g1_preflight()
        self.assertTrue(report.passed, msg=f"Preflight failed: {report.messages}")
        self.assertTrue(report.dds_topics_aligned)
        self.assertTrue(report.s0_wbc_locked)

    def test_v7_controller_obs80_to_act15(self) -> None:
        ctrl = OmniNSMv7S0Controller(onnx_path=None)
        obs = ctrl.build_obs_80(vel_cmd=(0.2, 0.0, 0.1))
        self.assertEqual(obs.shape, (80,))
        self.assertEqual(obs.dtype, np.float32)
        act = ctrl.step_action(obs)
        self.assertEqual(act.shape, (15,))
        self.assertTrue(np.all(np.isfinite(act)))
        tgt = ctrl.target_q15(act)
        self.assertEqual(tgt.shape, (15,))

    def test_v6_41dof_skill_obs180_to_act41_and_registry(self) -> None:
        skill = OmniNSMv641DoFSkill(onnx_path=None, steps_to_complete=2)
        obs = skill.build_obs_180()
        self.assertEqual(obs.shape, (180,))
        act = skill.predict_41dof(obs)
        self.assertEqual(act.shape, (41,))
        self.assertTrue(np.all(np.isfinite(act)))
        bench = skill.benchmark_inference(n_iters=5)
        self.assertTrue(bench["all_finite"])
        self.assertEqual(bench["obs_dim"], 180)
        self.assertEqual(bench["act_dim"], 41)

        registry = S1SkillRegistry()
        registry.register(skill)
        harness = G1HarnessAPI(s1_registry=registry)
        trace = harness.run_s1_skill(skill_name="omni_nsm_v6_41dof", max_duration_s=1.0)
        self.assertEqual(trace.status, ExecutionStatus.SUCCESS)
        self.assertEqual(trace.error_code, ErrorCode.NONE)

    def test_harness_recovery_switches_grasp_strategy_on_slip(self) -> None:
        runner = TrueContactInspireSceneRunner(
            prefer_live=False,
            default_object_id="am134_38_paper_bag_001",
            mock_attempt_outcomes=[
                {
                    "succeeded": False,
                    "failure_code": "PURE_PHYSICS_LIFT_SLIPPED",
                    "pure_physics_lift_cm": 1.2,
                    "arrived_hand_contacts": 0,
                    "arrived_contact_force_n": 0.0,
                },
                {
                    "succeeded": True,
                    "failure_code": None,
                    "pure_physics_lift_cm": 13.4,
                    "arrived_hand_contacts": 5,
                    "arrived_contact_force_n": 24.8,
                },
            ],
        )
        registry = S1SkillRegistry()
        registry.register(DexGraspV7PickLiftSkill(runner=runner, max_attempts=3))
        harness = G1HarnessAPI(s1_registry=registry)
        trace = harness.run_s1_skill(
            skill_name="dexgrasp_v7_pick_lift",
            target_object_id="am134_38_paper_bag_001",
        )
        self.assertEqual(trace.status, ExecutionStatus.SUCCESS)
        self.assertEqual(trace.error_code, ErrorCode.NONE)
        res = trace.arguments["exec_result"]
        self.assertEqual(res["attempts_used"], 2)
        self.assertEqual(res["attempts"][0]["grasp_mode"], "auto")
        self.assertEqual(res["attempts"][1]["grasp_mode"], "single_hand_pinch")
        self.assertGreaterEqual(res["pure_physics_lift_cm"], 5.0)

    def test_dynamic_kitchen_object_judge(self) -> None:
        replay = EpisodeReplayLog(
            episode_id="ep_test",
            task_prompt="Pick up am134_05_moka_coffee_pot_03_metal_001",
            model_provider="scripted",
            model_name="test-scripted",
            steps_completed=3,
            finished_reason="stop",
        )
        judge_ok = PhysicalAndVLMTaskJudge(
            _FakeDynEnv(
                {
                    "pelvis_z_m": 0.78,
                    "mug_lifted_m": 0.0,
                    "box_lifted_m": 0.0,
                    "drawer_opened_m": 0.0,
                    "door_angle_rad": 0.0,
                    "am134_05_moka_coffee_pot_03_metal_001_lifted_m": 0.11,
                }
            )
        )
        res_ok = judge_ok.evaluate("Pick up the moka pot", replay)
        self.assertTrue(res_ok.success)
        self.assertIn("moka_coffee_pot", res_ok.reason)

        judge_fail = PhysicalAndVLMTaskJudge(
            _FakeDynEnv(
                {
                    "pelvis_z_m": 0.58,
                    "am134_05_moka_coffee_pot_03_metal_001_lifted_m": 0.14,
                }
            )
        )
        res_fail = judge_fail.evaluate("Pick up the moka pot", replay)
        self.assertFalse(res_fail.success)
        self.assertEqual(res_fail.safety_violations, 1)

    def test_run_nl_task_cli_with_cerebellum_v7_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_nl_task.py"),
                    "--task",
                    "Pick up and lift the kitchen paper bag",
                    "--s2-backend",
                    "scripted",
                    "--sim-backend",
                    "mock",
                    "--cerebellum",
                    "v7",
                    "--target-object-id",
                    "am134_38_paper_bag_001",
                    "--output-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["cerebellum"], "v7")
            self.assertTrue(payload["judge"]["success"])
            self.assertIsNotNone(payload["cerebellum_report"])
            self.assertIsNotNone(payload["v6_41dof_report"])
            self.assertIsNotNone(payload["episode_exported"])
            self.assertTrue(Path(payload["episode_exported"]).exists())


if __name__ == "__main__":
    unittest.main()
