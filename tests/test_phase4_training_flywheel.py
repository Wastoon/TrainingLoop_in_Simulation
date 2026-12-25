"""Unit tests for Phase 4 curriculum, recorder, S2 distiller, S1 trainer, and flywheel."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.s1_registry import S1SkillRegistry
from roboticx_sim_harness.core.schemas import ExecutionStatus
from roboticx_sim_harness.training import (
    DualTrackFlywheelManager,
    FlywheelConfig,
    JudgeResult,
    LeRobotACTTrainerAdapter,
    LeRobotDatasetExporter,
    LightweightACTPolicy,
    OpenWorldCurriculumGenerator,
    S1FlywheelTrainer,
    SidecarEpisodeRecorder,
)


class TestPhase4TrainingFlywheel(unittest.TestCase):
    def test_curriculum_train_heldout_disjoint(self) -> None:
        gen = OpenWorldCurriculumGenerator(seed=7)
        train = gen.generate_batch(9, split="train")
        heldout = gen.generate_batch(9, split="heldout")
        self.assertTrue({t.task_id for t in train}.isdisjoint({t.task_id for t in heldout}))
        self.assertEqual(len({t.task_family for t in heldout}), 3)

    def test_recorder_hz_bounds_and_dirty_rejection(self) -> None:
        with self.assertRaises(ValueError):
            SidecarEpisodeRecorder(recording_hz=10.0)
        with self.assertRaises(ValueError):
            SidecarEpisodeRecorder(recording_hz=60.0)

        gen = OpenWorldCurriculumGenerator(seed=1)
        task = gen.generate_task(0, split="train")
        bridge = UnitreeDDSBridge(mode="mock")
        rec = SidecarEpisodeRecorder(recording_hz=30.0)
        rec.start_episode("ep_0", task)
        rec.capture_step(bridge, repeat_ticks=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = LeRobotDatasetExporter(tmpdir, fps=30.0)
            bad_judge = JudgeResult(task_id=task.task_id, success=False, score=0.0, reason="fail")
            self.assertIsNone(exporter.export_clean_episode(rec, task, bad_judge))
            good_judge = JudgeResult(task_id=task.task_id, success=True, score=1.0, reason="ok")
            out_path = exporter.export_clean_episode(rec, task, good_judge)
            self.assertIsNotNone(out_path)
            loaded = LeRobotDatasetExporter.load_clean_episodes(tmpdir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["arrays"]["observation.state"].shape, (6, 17))

    def test_s1_policy_save_load_and_hot_reload(self) -> None:
        gen = OpenWorldCurriculumGenerator(seed=3)
        bridge = UnitreeDDSBridge(mode="mock")
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_dir = Path(tmpdir) / "ds"
            ck_dir = Path(tmpdir) / "ck"
            exporter = LeRobotDatasetExporter(ds_dir, fps=30.0)
            for i in range(6):
                task = gen.generate_task(i, split="train")
                rec = SidecarEpisodeRecorder(recording_hz=30.0)
                rec.start_episode(f"ep_{i}", task)
                q_goal = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
                q_goal["right_shoulder_pitch_joint"] = -0.35
                q_goal["right_elbow_joint"] = 0.55
                bridge.set_mock_state(q={n: 0.0 for n in UPPER_BODY_JOINT_NAMES})
                rec.capture_step(bridge, action_q_dict=q_goal, repeat_ticks=6)
                exporter.export_clean_episode(
                    rec, task, JudgeResult(task_id=task.task_id, success=True, score=1.0, reason="ok")
                )

            reg = S1SkillRegistry()
            trainer = S1FlywheelTrainer(skill_name="act_test", epochs=80, heldout_min_success_rate=0.6)
            eval_harness = G1HarnessAPI(dds_bridge=UnitreeDDSBridge(mode="mock"), s1_registry=reg)
            report = trainer.train_and_maybe_hot_reload(
                dataset_dir=ds_dir,
                checkpoint_dir=ck_dir,
                s1_registry=reg,
                eval_harness=eval_harness,
                version="1.2.3",
                heldout_eval_episodes=3,
            )
            self.assertTrue(report.converged)
            self.assertTrue(report.hot_reloaded)
            loaded_pol = LightweightACTPolicy.load(ck_dir)
            self.assertEqual(loaded_pol.version, "1.2.3")
            run_tr = eval_harness.run_s1_skill("act_test")
            self.assertEqual(run_tr.status, ExecutionStatus.SUCCESS)

    def test_flywheel_mini_run_and_skill_ab(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = DualTrackFlywheelManager(
                config=FlywheelConfig(num_episodes=12, min_episodes_to_trigger_s1=6, inject_failure_rate=0.25, seed=9)
            )
            summary = mgr.run_flywheel(Path(tmpdir) / "ds", Path(tmpdir) / "ck")
            self.assertEqual(summary.crashes, 0)
            self.assertEqual(summary.episodes_run, 12)
            self.assertGreater(summary.clean_episodes_exported, 0)
            self.assertGreater(summary.skills_distilled_count, 0)
            ab = mgr.evaluate_ab_skill_injection(num_tasks=6)
            self.assertTrue(ab["passed"], msg=str(ab))

    def test_lerobot_gpu_adapter_fails_cleanly_locally(self) -> None:
        with self.assertRaises(RuntimeError):
            LeRobotACTTrainerAdapter()


if __name__ == "__main__":
    unittest.main()
