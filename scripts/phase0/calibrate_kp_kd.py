#!/usr/bin/env python3
"""Calibrate / verify upper-body 17-DOF Kp/Kd trajectory tracking (< 0.03 rad)."""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES


def build_smooth_test_trajectory(
    duration_s: float = 3.0, control_hz: float = 50.0, amplitude_rad: float = 0.20
) -> List[Dict[str, float]]:
    """Generate a smooth C1 cosine-windowed sinusoidal trajectory for all 17 upper DOF."""
    steps = max(2, int(duration_s * control_hz))
    traj: List[Dict[str, float]] = []
    for i in range(steps):
        t = i / control_hz
        # Smooth ramp envelope so velocity starts & ends at 0
        env = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / (steps - 1)))
        wp: Dict[str, float] = {}
        for j_idx, name in enumerate(UPPER_BODY_JOINT_NAMES):
            freq = 0.35 + 0.03 * (j_idx % 4)
            scale = 0.5 if name.startswith("waist_") else 1.0
            wp[name] = env * amplitude_rad * scale * math.sin(2.0 * math.pi * freq * t)
        traj.append(wp)
    return traj


def run_tracking_verification(
    mode: str = "mock",
    threshold_rad: float = 0.03,
    duration_s: float = 3.0,
    control_hz: float = 50.0,
) -> Dict[str, object]:
    bridge = UnitreeDDSBridge(mode=mode, control_hz=control_hz)
    # Smoothly engage rt/arm_sdk weight slot 29 before running tracking benchmark
    bridge.send_upper_body_target(
        {n: 0.0 for n in UPPER_BODY_JOINT_NAMES},
        duration_s=0.6,
        control_hz=control_hz,
        target_weight=1.0,
    )
    waypoints = build_smooth_test_trajectory(duration_s=duration_s, control_hz=control_hz)
    metrics = bridge.follow_upper_body_trajectory(
        waypoints=waypoints, dt_s=1.0 / control_hz, target_weight=1.0
    )
    passed = float(metrics["max_abs_error_rad"]) < threshold_rad
    return {
        "mode": mode,
        "threshold_rad": threshold_rad,
        "max_abs_error_rad": round(float(metrics["max_abs_error_rad"]), 6),
        "rms_error_rad": round(float(metrics["rms_error_rad"]), 6),
        "steps": metrics["steps"],
        "control_hz": metrics["control_hz"],
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mock", "sim_dds", "real_g1"], default="mock")
    parser.add_argument("--threshold-rad", type=float, default=0.03)
    parser.add_argument("--duration-s", type=float, default=3.0)
    args = parser.parse_args()
    result = run_tracking_verification(
        mode=args.mode, threshold_rad=args.threshold_rad, duration_s=args.duration_s
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
