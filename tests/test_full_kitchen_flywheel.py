"""Unit tests for the full ai043_kitchen simulation-to-training closed-loop flywheel."""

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

from roboticx_sim_harness.core.schemas import Pose6D  # noqa: E402
from roboticx_sim_harness.core.skill_library import SkillLibrary  # noqa: E402
from roboticx_sim_harness.training import (  # noqa: E402
    CurriculumTask,
    JudgeResult,
    LeRobotDatasetExporter,
    S2SkillDistiller,
    SidecarEpisodeRecorder,
)


class TestFullKitchenFlywheel(unittest.TestCase):
    def test_recorder_ingest_upper_body_trajectory_and_cleanliness(self) -> None:
        task = CurriculumTask(
            task_id="t1",
            task_family="occlusion_grasp",
            split="train",
            instruction="Lift paper bag",
            target_object_id="am134_38_paper_bag_001",
            target_label="paper bag",
            target_pose_pelvis=Pose6D(x=0.35, y=0.0, z=0.18),
        )
        rec = SidecarEpisodeRecorder(recording_hz=25.0)
        rec.start_episode("ep_ok", task)
        q = np.zeros((16, 17), dtype=np.float32)
        dq = np.zeros((16, 17), dtype=np.float32)
        act = np.full((16, 17), 0.1, dtype=np.float32)
        count = rec.ingest_upper_body_trajectory(q, dq, act)
        self.assertEqual(count, 16)
        self.assertEqual(len(rec.frames), 16)

        with tempfile.TemporaryDirectory() as tmp:
            exp = LeRobotDatasetExporter(tmp, fps=25.0)
            ok_res = JudgeResult(task_id="t1", success=True, score=1.0, reason="lifted")
            ep_path = exp.export_clean_episode(rec, task, ok_res)
            self.assertIsNotNone(ep_path)
            self.assertTrue(ep_path.exists())

            bad_res = JudgeResult(task_id="t1", success=False, score=0.0, reason="slipped")
            self.assertIsNone(exp.export_clean_episode(rec, task, bad_res))

    def test_s2_distiller_cerebellum_trace(self) -> None:
        lib = SkillLibrary()
        distiller = S2SkillDistiller(lib)
        task = CurriculumTask(
            task_id="moka",
            task_family="occlusion_grasp",
            split="train",
            instruction="Lift moka pot",
            target_object_id="am134_05_moka_coffee_pot_03_metal_001",
            target_label="moka pot",
            target_pose_pelvis=Pose6D(x=0.35, y=0.0, z=0.18),
        )
        d_raw = distiller.distill_cerebellum_trace(
            task,
            {
                "raw_audit_reason": "TOO_FAR_FROM_EDGE_0.86m_GT_0.52m",
                "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT",
            },
            JudgeResult(task_id="moka", success=False, score=0.0, reason="unreachable"),
        )
        self.assertIn("distilled_reach_audit_edge_check", d_raw.distilled_skill_ids)

        d_pinch = distiller.distill_cerebellum_trace(
            task,
            {
                "raw_audit_reason": "TOO_FAR_FROM_EDGE_0.86m_GT_0.52m",
                "grasp_mode": "single_hand_pinch",
                "attempts_used": 2,
            },
            JudgeResult(task_id="moka", success=True, score=1.0, reason="lifted"),
        )
        self.assertIn("distilled_dexgrasp_strategy_single_hand_pinch", d_pinch.distilled_skill_ids)
        self.assertIsNotNone(lib.get("distilled_reach_audit_edge_check"))
        self.assertIsNotNone(lib.get("distilled_dexgrasp_strategy_single_hand_pinch"))

    def test_full_kitchen_flywheel_script_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_full_kitchen_flywheel.py"),
                    "--scene",
                    "ai043_kitchen",
                    "--s2-backend",
                    "scripted",
                    "--cerebellum",
                    "none",
                    "--trainer",
                    "lightweight",
                    "--output-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["overall_passed"])
            self.assertGreaterEqual(payload["clean_episodes_exported"], 1)
            self.assertGreaterEqual(payload["skills_count"], 1)
            self.assertTrue(payload["s1_training_report"]["converged"])
            self.assertTrue(payload["s1_training_report"]["hot_reloaded"])
            self.assertTrue(payload["post_hot_reload_mcp_ok"])
            self.assertTrue(payload["real_g1_preflight"]["passed"])
            self.assertTrue((Path(tmp) / "flywheel_closed_loop_report.json").exists())


if __name__ == "__main__":
    unittest.main()

