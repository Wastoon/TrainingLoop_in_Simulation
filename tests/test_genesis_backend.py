"""Unit tests for Genesis (sim_genesis) backend, camera pose alignment, and CLI integration."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from roboticx_sim_harness.backends import (
    GenesisInteractiveSimEnv,
    PhysicalAndVLMTaskJudge,
    build_harness_from_config,
    compute_genesis_camera_pose,
    run_real_g1_preflight,
)
from roboticx_sim_harness.backends.camera_alignment import (
    extrinsics_to_link_T_cam_gl,
    load_camera_extrinsics,
    project_point_cv,
    unproject_pixel_cv,
)
from roboticx_sim_harness.config import get_repo_root, load_harness_config
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES
from roboticx_sim_harness.runtime import EpisodeReplayLog


class TestGenesisBackend(unittest.TestCase):
    def test_sim_genesis_config_factory_and_preflight(self) -> None:
        cfg = load_harness_config(
            backend="sim_genesis",
            s2_model="local_vllm",
            mcp_transport="streamable-http",
        )
        self.assertEqual(cfg.backend.backend, "sim_genesis")
        self.assertEqual(cfg.backend.sim.renderer, "rasterizer")
        self.assertEqual(cfg.backend.sim.backend_device, "gpu")
        self.assertEqual(cfg.backend.dds.hand_type, "inspire_5finger")
        self.assertTrue(cfg.backend.s0_wbc.lower_body_locked)

        harness, gateway = build_harness_from_config(cfg)
        self.assertEqual(harness.dds_bridge.mode, "mock")
        self.assertEqual(len(gateway.list_tools()), 16)

        report = run_real_g1_preflight()
        self.assertTrue(report.passed, msg=str(report.messages))

    def test_genesis_camera_pose_alignment_all_three_cameras(self) -> None:
        ext_path = get_repo_root() / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
        cams = load_camera_extrinsics(ext_path)
        self.assertEqual(
            {c.name for c in cams},
            {"head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"},
        )

        # Test against a non-trivial rotated & translated parent link world pose
        theta = 0.37
        T_world_link = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0, 0.12],
                [np.sin(theta), np.cos(theta), 0.0, -0.08],
                [0.0, 0.0, 1.0, 0.91],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        for cam in cams:
            pos, lookat, up = compute_genesis_camera_pose(T_world_link, cam)
            T_expected = T_world_link @ extrinsics_to_link_T_cam_gl(cam)

            # Reconstruct OpenGL orthonormal basis [right, up, -forward]
            z_neg = lookat - pos  # forward = -Z_gl
            z_neg = z_neg / np.linalg.norm(z_neg)
            y_axis = up / np.linalg.norm(up)
            x_axis = np.cross(z_neg, y_axis)
            x_axis = x_axis / np.linalg.norm(x_axis)
            R_reconstructed = np.column_stack([x_axis, y_axis, -z_neg])

            rot_err = float(np.max(np.abs(R_reconstructed - T_expected[:3, :3])))
            pos_err_cm = float(np.linalg.norm(pos - T_expected[:3, 3]) * 100.0)
            self.assertLess(rot_err, 1e-6, msg=f"{cam.name} rot_err={rot_err}")
            self.assertLess(pos_err_cm, 1e-4, msg=f"{cam.name} pos_err_cm={pos_err_cm}")

            # Verify 3D round-trip reprojection error << 1.5 cm
            p_link = np.array([0.05, 0.02, 0.50], dtype=np.float64)
            if cam.name == "head_rgbd":
                p_link = np.array([0.55, 0.04, 0.35], dtype=np.float64)
            else:
                p_link = np.array([0.04, 0.01, -0.45], dtype=np.float64)
            uv, z = project_point_cv(p_link, cam)
            p_back = unproject_pixel_cv(uv, z, cam)
            reproj_cm = float(np.linalg.norm(p_link - p_back) * 100.0)
            self.assertLess(reproj_cm, 1e-4, msg=f"{cam.name} reproj_cm={reproj_cm}")

    def test_genesis_fallback_rgbd_dr_and_judge(self) -> None:
        env = GenesisInteractiveSimEnv(
            render_width=160,
            render_height=120,
            prefer_genesis=False,
            domain_randomization=False,
        )
        self.assertEqual(env.backend_name, "genesis_synthetic_fallback")
        self.assertFalse(env.is_live)

        q_zero = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
        frame = env.capture_frame("head_rgbd", q_zero)
        self.assertEqual(frame.rgb.shape, (120, 160, 3))
        self.assertEqual(frame.rgb.dtype, np.uint8)
        self.assertEqual(frame.depth_m.shape, (120, 160))

        # Verify visual domain randomization deterministically alters RGB without changing shape
        env_dr = GenesisInteractiveSimEnv(
            render_width=160,
            render_height=120,
            prefer_genesis=False,
            domain_randomization=True,
        )
        env_dr.randomize_visual_domain(seed=123)
        frame_dr = env_dr.capture_frame("head_rgbd", q_zero)
        self.assertEqual(frame_dr.rgb.shape, frame.rgb.shape)
        self.assertEqual(frame_dr.rgb.dtype, np.uint8)
        self.assertFalse(np.array_equal(frame_dr.rgb, frame.rgb))

        # Verify physical deltas & judge parity
        env.set_mock_deltas(drawer_opened_m=0.12)
        deltas = env.get_physical_deltas()
        self.assertAlmostEqual(deltas["drawer_opened_m"], 0.12, places=4)
        replay = EpisodeReplayLog(
            task_prompt="pull drawer", model_provider="scripted", model_name="test"
        )
        judge = PhysicalAndVLMTaskJudge(sim_env=env)
        res = judge.evaluate("Pull the drawer open", replay)
        self.assertTrue(res.success)

        env.reset()
        self.assertAlmostEqual(env.get_physical_deltas()["drawer_opened_m"], 0.0, places=4)
        env.close()

    def test_run_nl_task_cli_genesis_backend(self) -> None:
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
                    "genesis",
                    "--domain-randomization",
                    "--output-dir",
                    tmpdir,
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = json.loads(proc.stdout)
            self.assertTrue(out["sim_env_backend"].startswith("genesis_"))
            self.assertEqual(out["hand_type"], "inspire_5finger")
            self.assertGreater(out["steps_completed"], 0)
            self.assertTrue((Path(tmpdir) / "replay.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "skill_library.json").exists())


if __name__ == "__main__":
    unittest.main()
