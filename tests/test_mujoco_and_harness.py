"""Unit tests for MuJoCoDryRunSandbox gating and G1HarnessAPI baseline."""

from __future__ import annotations

import unittest

from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox
from roboticx_sim_harness.core.g1_specs import G1JointMapper, compute_arm_fk_pelvis
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.schemas import ErrorCode, ExecutionStatus, Pose6D


class TestMuJoCoAndHarness(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = G1JointMapper()
        self.sandbox = MuJoCoDryRunSandbox(mapper=self.mapper)
        self.harness = G1HarnessAPI(sandbox=self.sandbox, mapper=self.mapper)

    def test_dry_run_passes_safe_pose(self) -> None:
        wp = self.mapper.default_upper_body_pose()
        wp.update({"right_shoulder_pitch_joint": -0.35, "right_elbow_joint": 0.55})
        diag = self.sandbox.dry_run_waypoints([wp], payload_kg=0.5)
        self.assertTrue(diag.passed, msg=diag.message)
        self.assertEqual(diag.error_code, ErrorCode.NONE)

    def test_dry_run_blocks_self_collision(self) -> None:
        wp = self.mapper.default_upper_body_pose()
        wp.update(
            {
                "left_shoulder_pitch_joint": -0.6,
                "left_shoulder_roll_joint": -0.75,
                "left_elbow_joint": 0.5,
                "right_shoulder_pitch_joint": -0.6,
                "right_shoulder_roll_joint": 0.75,
                "right_elbow_joint": 0.5,
            }
        )
        diag = self.sandbox.dry_run_waypoints([wp])
        self.assertFalse(diag.passed)
        self.assertEqual(diag.error_code, ErrorCode.SELF_COLLISION)

    def test_dry_run_blocks_torque_overload(self) -> None:
        wp = self.mapper.default_upper_body_pose()
        wp.update({"right_shoulder_pitch_joint": -0.4, "right_elbow_joint": 0.5})
        diag = self.sandbox.dry_run_waypoints([wp], payload_kg=3.0)
        self.assertFalse(diag.passed)
        self.assertEqual(diag.error_code, ErrorCode.TORQUE_LIMIT_EXCEEDED)

    def test_dry_run_blocks_com_or_joint_limits(self) -> None:
        wp = self.mapper.default_upper_body_pose()
        wp["left_elbow_joint"] = 3.5  # Out of range
        diag = self.sandbox.dry_run_waypoints([wp])
        self.assertFalse(diag.passed)
        self.assertEqual(diag.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT)

    def test_dry_run_blocks_leg_joint_command(self) -> None:
        diag = self.sandbox.dry_run_waypoints([{"left_knee_joint": 0.3}])
        self.assertFalse(diag.passed)
        self.assertEqual(diag.error_code, ErrorCode.LOWER_BODY_ISOLATION_VIOLATION)

    def test_harness_move_eef_success_and_out_of_reach(self) -> None:
        # Compute a guaranteed reachable pose from FK
        q_sample = self.mapper.default_upper_body_pose()
        q_sample.update(
            {
                "right_shoulder_pitch_joint": -0.55,
                "right_shoulder_roll_joint": -0.10,
                "right_elbow_joint": 0.60,
            }
        )
        target_mat = compute_arm_fk_pelvis("right", q_sample)["eef"]
        target_pose = Pose6D.from_matrix(target_mat)

        ok_trace = self.harness.move_eef("right", target_pose, duration_s=1.0)
        self.assertEqual(ok_trace.status, ExecutionStatus.SUCCESS, msg=ok_trace.message)
        self.assertLess(ok_trace.metrics["pos_error_m"], 0.03)

        blocked_trace = self.harness.move_eef("right", Pose6D(x=0.85, y=-0.15, z=0.25))
        self.assertEqual(blocked_trace.status, ExecutionStatus.BLOCKED)
        self.assertEqual(blocked_trace.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT)

    def test_harness_move_arm_to_inspect(self) -> None:
        # Target slightly in front of left shoulder
        trace = self.harness.move_arm_to_inspect(
            arm="left",
            target_point_pelvis=[0.42, 0.16, 0.18],
            distance_m=0.20,
            elevation_deg=15.0,
            azimuth_deg=0.0,
            duration_s=1.0,
        )
        self.assertEqual(trace.primitive_name, "move_arm_to_inspect")
        self.assertEqual(trace.status, ExecutionStatus.SUCCESS, msg=trace.message)


if __name__ == "__main__":
    unittest.main()
