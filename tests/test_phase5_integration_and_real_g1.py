"""Unit tests for Phase 5 backend factory, real_g1 preflight, and end-to-end release bundle."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from roboticx_sim_harness.backends import (
    build_harness_from_config,
    run_real_g1_preflight,
)
from roboticx_sim_harness.config import load_harness_config, load_yaml_file
from roboticx_sim_harness.core.skill_library import SkillLibrary
from roboticx_sim_harness.training import (
    LeRobotDatasetExporter,
    LightweightACTPolicy,
    run_phase5_end_to_end_bundle,
)


class TestPhase5IntegrationAndRealG1(unittest.TestCase):
    def test_build_harness_from_config_sim_and_real(self) -> None:
        sim_cfg = load_harness_config(backend="sim_mujoco", mcp_transport="stdio")
        harness, gateway = build_harness_from_config(sim_cfg)
        self.assertEqual(harness.dds_bridge.mode, "mock")
        self.assertEqual(len(gateway.list_tools()), 16)

        real_cfg = load_harness_config(backend="real_g1", mcp_transport="stdio")
        with self.assertRaises(RuntimeError) as ctx:
            build_harness_from_config(real_cfg)
        self.assertIn("unitree_sdk2py", str(ctx.exception))

    def test_real_g1_preflight_passes_all_checks(self) -> None:
        report = run_real_g1_preflight()
        self.assertTrue(report.passed, msg=str(report.messages))
        self.assertTrue(report.dds_topics_aligned)
        self.assertTrue(report.s0_wbc_locked)
        self.assertTrue(report.camera_extrinsics_aligned)
        self.assertTrue(report.real_g1_mode_routed)

    def test_phase5_end_to_end_bundle_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "bundle"
            result = run_phase5_end_to_end_bundle(
                output_dir=out_dir,
                num_train_episodes=24,
                num_heldout_tasks=9,
                eval_max_steps=5,
                seed=42,
            )
            self.assertTrue(result["overall_passed"], msg=str(result))
            comp = result["flywheel_comparison"]
            self.assertGreaterEqual(comp["success_rate_gain"], 0.20)
            self.assertLess(
                comp["post_flywheel"]["mean_duration_s"],
                comp["baseline"]["mean_duration_s"],
            )

            manifest = result["deliverable_bundle"]
            self.assertTrue(manifest["files_present"])
            # Reload every deliverable artifact to verify integrity
            eps = LeRobotDatasetExporter.load_clean_episodes(manifest["dataset_dir"])
            self.assertGreater(len(eps), 0)
            lib = SkillLibrary.load_json(manifest["skill_library_path"])
            self.assertGreater(len(lib.list_all()), 0)
            pol = LightweightACTPolicy.load(manifest["s1_checkpoint_dir"])
            self.assertEqual(pol.name, "g1_act_generalist")
            real_yaml = load_yaml_file(manifest["real_g1_config_path"])
            self.assertEqual(real_yaml["backend"], "real_g1")


if __name__ == "__main__":
    unittest.main()
