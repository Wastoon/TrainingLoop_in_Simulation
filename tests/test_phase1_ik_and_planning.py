"""Unit tests for Phase 1 fast IK, Jacobian accuracy, voxel planner, and trajectories."""

from __future__ import annotations

import math
import time
import unittest

import numpy as np

from roboticx_sim_harness.core.g1_specs import (
    G1JointMapper,
    SHOULDER_OFFSET_IN_TORSO_M,
    compute_arm_fk_pelvis,
    compute_torso_transform_pelvis,
    get_arm_joint_names,
)
from roboticx_sim_harness.core.schemas import Pose6D
from roboticx_sim_harness.planning import (
    BoxObstacle,
    FastAnalytic7DOFIKSolver,
    PlanningScene,
    SphereObstacle,
    VoxelCollisionAvoidancePlanner,
    arm_scene_clearance_m,
    compute_arm_pos_and_jacobian,
    generate_arc_cartesian_poses,
    generate_linear_cartesian_poses,
    synchronize_bimanual_waypoints,
)


class TestPhase1IKAndPlanning(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = G1JointMapper()
        self.ik = FastAnalytic7DOFIKSolver(mapper=self.mapper)

    def test_analytic_jacobian_matches_finite_difference(self) -> None:
        q_full = self.mapper.default_upper_body_pose()
        for arm in ("left", "right"):
            names = get_arm_joint_names(arm)  # type: ignore[arg-type]
            q7 = np.array([-0.45, 0.2 if arm == "left" else -0.2, 0.15, 0.75, 0.1, -0.2, 0.3])
            T_torso = compute_torso_transform_pelvis(q_full)
            p_sh = T_torso[:3, 3] + T_torso[:3, :3] @ SHOULDER_OFFSET_IN_TORSO_M[arm]  # type: ignore[index]
            p0, J_ana, _ = compute_arm_pos_and_jacobian(q7, T_torso[:3, :3], p_sh)

            # Verify FK matches g1_specs.compute_arm_fk_pelvis exactly
            q_check = dict(q_full)
            for i, n in enumerate(names):
                q_check[n] = float(q7[i])
            p_ref = compute_arm_fk_pelvis(arm, q_check)["eef"][:3, 3]  # type: ignore[arg-type]
            self.assertTrue(np.allclose(p0, p_ref, atol=1e-9))

            eps = 1e-6
            J_num = np.zeros((3, 4), dtype=np.float64)
            for col in range(4):
                q_p = q7.copy()
                q_p[col] += eps
                p_p, _, _ = compute_arm_pos_and_jacobian(q_p, T_torso[:3, :3], p_sh)
                J_num[:, col] = (p_p - p0) / eps
            self.assertTrue(np.allclose(J_ana, J_num, atol=1e-5), msg=f"{J_ana} vs {J_num}")

    def test_fast_ik_under_2ms_mean_and_orientation_mode(self) -> None:
        rng = np.random.default_rng(0)
        latencies_ms = []
        for _ in range(30):
            q_sample = self.mapper.default_upper_body_pose()
            q_sample["right_shoulder_pitch_joint"] = float(rng.uniform(-1.2, -0.3))
            q_sample["right_shoulder_roll_joint"] = float(rng.uniform(-0.6, 0.0))
            q_sample["right_elbow_joint"] = float(rng.uniform(0.3, 1.4))
            target = Pose6D.from_matrix(compute_arm_fk_pelvis("right", q_sample)["eef"])
            t0 = time.perf_counter()
            sol = self.ik.solve("right", target, self.mapper.default_upper_body_pose())
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsNotNone(sol)
        self.assertLess(float(np.mean(latencies_ms)), 2.0)

        # Orientation-aware IK solve
        q_ori = self.mapper.default_upper_body_pose()
        q_ori.update(
            {
                "left_shoulder_pitch_joint": -0.5,
                "left_elbow_joint": 0.7,
                "left_wrist_pitch_joint": 0.3,
            }
        )
        t_ori = Pose6D.from_matrix(compute_arm_fk_pelvis("left", q_ori)["eef"])
        sol_ori = self.ik.solve(
            "left", t_ori, self.mapper.default_upper_body_pose(), match_orientation=True
        )
        self.assertIsNotNone(sol_ori)

    def test_voxel_planner_detours_around_blocking_box(self) -> None:
        q_start = self.mapper.default_upper_body_pose()
        q_start.update({"right_shoulder_pitch_joint": -0.35, "right_elbow_joint": 0.70})
        q_goal_full = self.mapper.default_upper_body_pose()
        q_goal_full.update({"right_shoulder_pitch_joint": -1.05, "right_elbow_joint": 0.65})
        q_goal_arm = {n: q_goal_full[n] for n in get_arm_joint_names("right")}

        p_s = compute_arm_fk_pelvis("right", q_start)["eef"][:3, 3]
        p_g = compute_arm_fk_pelvis("right", q_goal_full)["eef"][:3, 3]
        mid = 0.5 * (p_s + p_g)
        scene = PlanningScene(
            boxes=[BoxObstacle("wall_box", (float(mid[0]), float(mid[1]), float(mid[2])), (0.04, 0.04, 0.04))],
            clearance_margin_m=0.015,
        )
        planner = VoxelCollisionAvoidancePlanner(mapper=self.mapper, ik_solver=self.ik, seed=42)
        res = planner.plan_arm_path("right", q_start, q_goal_arm, scene)
        self.assertTrue(res.success, msg=res.message)
        for wp in res.waypoints:
            self.assertGreaterEqual(arm_scene_clearance_m("right", wp, q_start, scene), 0.0)

    def test_linear_arc_and_bimanual_trajectory_builders(self) -> None:
        start = Pose6D(x=0.30, y=-0.15, z=0.20)
        lin = generate_linear_cartesian_poses(start, "+x", 0.10, step_size_m=0.02)
        self.assertEqual(len(lin), 5)
        self.assertAlmostEqual(lin[-1].x, 0.40, places=6)

        pivot = (0.30, -0.35, 0.20)  # radius = 0.20 m
        arc = generate_arc_cartesian_poses(start, pivot, "+z", math.pi / 2.0, num_steps=10)
        self.assertEqual(len(arc), 10)
        # Constant radius invariant around hinge pivot
        for pose in arc:
            r = math.hypot(pose.x - pivot[0], pose.y - pivot[1])
            self.assertAlmostEqual(r, 0.20, places=5)

        base = self.mapper.default_upper_body_pose()
        merged_default = synchronize_bimanual_waypoints([base, base], [base, base, base, base], base)
        self.assertEqual(len(merged_default), 8)
        merged_exact = synchronize_bimanual_waypoints(
            [base, base], [base, base, base, base], base, num_steps=4
        )
        self.assertEqual(len(merged_exact), 4)


if __name__ == "__main__":
    unittest.main()
