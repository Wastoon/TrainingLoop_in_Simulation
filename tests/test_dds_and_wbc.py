"""Unit tests for LowerBodyIsolationGuard and UnitreeDDSBridge."""

from __future__ import annotations

import math
import unittest

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.backends.wbc_guard import LowerBodyIsolationGuard
from roboticx_sim_harness.core.g1_specs import (
    ARM_SDK_WEIGHT_INDEX,
    LowerBodyIsolationError,
    UPPER_BODY_JOINT_NAMES,
)


class TestDDSAndWBC(unittest.TestCase):
    def test_wbc_guard_blocks_legs_and_fast_weight_jump(self) -> None:
        guard = LowerBodyIsolationGuard(max_weight_ramp_rate_per_s=2.0)
        with self.assertRaises(LowerBodyIsolationError):
            guard.validate_command({"right_ankle_pitch_joint": 0.1}, 0.5, 0.5, 0.02)
        with self.assertRaises(LowerBodyIsolationError):
            guard.validate_command({"waist_yaw_joint": 0.0}, 1.0, 0.0, 0.02)
        clamped = guard.clamp_weight_step(1.0, 0.0, 0.02)
        self.assertAlmostEqual(clamped, 0.04, places=6)

    def test_mock_dds_smooth_tracking_under_0_03_rad(self) -> None:
        bridge = UnitreeDDSBridge(mode="mock", control_hz=50.0)
        bridge.send_upper_body_target(
            {n: 0.0 for n in UPPER_BODY_JOINT_NAMES},
            duration_s=0.6,
            target_weight=1.0,
        )
        self.assertAlmostEqual(
            bridge.last_cmd_buffer[ARM_SDK_WEIGHT_INDEX], 1.0, places=5
        )
        steps = 150
        dt = 0.02
        waypoints = []
        for i in range(steps):
            env = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / (steps - 1)))
            t = i * dt
            waypoints.append(
                {n: env * 0.2 * math.sin(2.0 * math.pi * 0.4 * t) for n in UPPER_BODY_JOINT_NAMES}
            )
        metrics = bridge.follow_upper_body_trajectory(waypoints, dt_s=dt, target_weight=1.0)
        self.assertLess(metrics["max_abs_error_rad"], 0.03)

    def test_real_g1_mode_raises_clear_error_without_sdk2(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            UnitreeDDSBridge(mode="real_g1")
        self.assertIn("unitree_sdk2py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
