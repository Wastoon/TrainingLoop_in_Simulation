"""Unit tests for Phase 2 open perception, wrist camera axis, and active vision."""

from __future__ import annotations

import unittest

import numpy as np

from roboticx_sim_harness.backends.camera_alignment import (
    extrinsics_to_link_T_cam_cv,
    load_camera_extrinsics,
)
from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.g1_specs import G1JointMapper
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.schemas import ErrorCode, ExecutionStatus, Pose6D
from roboticx_sim_harness.perception import (
    AnyGraspPredictor,
    GroundingDINODetector,
    SAM2Segmentor,
    SyntheticObject,
    SyntheticRGBDScene,
    backproject_mask_to_pelvis,
    create_perception_pipeline,
    run_active_vision_refinement,
)


class TestPhase2PerceptionAndActiveVision(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = G1JointMapper()

    def test_wrist_cameras_point_outward_along_minus_z(self) -> None:
        ext_path = get_repo_root() / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
        cams = {c.name: c for c in load_camera_extrinsics(ext_path)}
        for name in ("left_wrist_rgbd", "right_wrist_rgbd"):
            T_cv = extrinsics_to_link_T_cam_cv(cams[name])
            fwd = T_cv[:3, 2]
            self.assertTrue(np.allclose(fwd, np.array([0.0, 0.0, -1.0]), atol=1e-5))

    def test_zbuffer_backprojection_roundtrip_noiseless(self) -> None:
        obj = SyntheticObject(
            "cube_01", "red cube", "toy", Pose6D(x=0.50, y=0.0, z=0.28), (0.08, 0.08, 0.08), "box"
        )
        scene = SyntheticRGBDScene(objects=[obj], render_scale=0.35, depth_noise_std_m=0.0)
        frame = scene.capture_frame("head_rgbd", self.mapper.default_upper_body_pose())
        assert frame.instance_id_map is not None
        mask = frame.instance_id_map == frame.object_id_to_index["cube_01"]
        pts = backproject_mask_to_pelvis(frame, mask)
        self.assertGreater(pts.shape[0], 50)
        # All back-projected points lie close to the box surface (within ~6 mm quantization)
        rel = np.abs(pts - np.array([0.50, 0.0, 0.28]))
        self.assertLess(float(np.max(rel)), 0.055)

    def test_active_vision_reduces_occluded_pose_error_over_50_pct(self) -> None:
        target = SyntheticObject(
            "occ_mug", "ceramic mug", "drinkware", Pose6D(x=0.45, y=0.14, z=0.22), (0.08, 0.08, 0.11), "cylinder"
        )
        occluder = SyntheticObject(
            "wall_l", "occluder box", "obstacle", Pose6D(x=0.31, y=0.075, z=0.31), (0.04, 0.09, 0.12), "box", is_occluder=True
        )
        scene = SyntheticRGBDScene(
            objects=[occluder, target], render_scale=0.35, depth_noise_std_m=0.001, seed=11
        )
        bridge = UnitreeDDSBridge(mode="mock", mapper=self.mapper)
        pipeline = create_perception_pipeline(
            mode="synthetic", scene=scene, q_provider=lambda: bridge.get_lowstate()["upper_body_q"]
        )
        harness = G1HarnessAPI(dds_bridge=bridge, perception_provider=pipeline, mapper=self.mapper)

        out = run_active_vision_refinement(
            harness=harness,
            pipeline=pipeline,
            object_query="ceramic mug",
            inspect_distance_m=0.20,
            inspect_elevation_deg=18.0,
            inspect_azimuth_deg=48.0,
        )
        self.assertTrue(out["triggered"])
        self.assertGreater(out["initial_occlusion_ratio"], 0.50)
        self.assertEqual(out["inspect_status"], ExecutionStatus.SUCCESS.value)
        init_err = float(np.linalg.norm(out["initial_pose"].position_array() - target.pose_pelvis.position_array()))
        ref_err = float(np.linalg.norm(out["refined_pose"].position_array() - target.pose_pelvis.position_array()))
        self.assertLessEqual(ref_err, init_err * 0.50)

    def test_gpu_perception_adapters_fail_cleanly_locally(self) -> None:
        import importlib.util

        if importlib.util.find_spec("transformers") is None:
            with self.assertRaises(RuntimeError):
                GroundingDINODetector()
        if importlib.util.find_spec("sam2") is None:
            with self.assertRaises(RuntimeError):
                SAM2Segmentor()
        if importlib.util.find_spec("gsnet") is None:
            with self.assertRaises(RuntimeError):
                AnyGraspPredictor()


if __name__ == "__main__":
    unittest.main()
