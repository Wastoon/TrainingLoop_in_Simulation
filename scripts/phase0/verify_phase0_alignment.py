#!/usr/bin/env python3
"""End-to-end Phase 0 acceptance verifier (runs locally with zero external sim binaries)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "phase0"))

from calibrate_kp_kd import run_tracking_verification  # noqa: E402
from patch_g1_mjcf_cameras import patch_mjcf_with_cameras, read_cameras_from_mjcf  # noqa: E402
from patch_g1_usd_cameras import patch_usd_with_cameras, read_cameras_from_usd_manifest  # noqa: E402
from roboticx_sim_harness.backends.camera_alignment import (  # noqa: E402
    compute_dual_sim_reprojection_error_cm,
)
from roboticx_sim_harness.backends.isaaclab_bridge import IsaacLabSimBridge  # noqa: E402
from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox  # noqa: E402
from roboticx_sim_harness.config import load_harness_config  # noqa: E402
from roboticx_sim_harness.core.g1_specs import (  # noqa: E402
    G1JointMapper,
    LEG_JOINT_NAMES,
    LowerBodyIsolationError,
    UPPER_BODY_JOINT_NAMES,
)
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.schemas import (  # noqa: E402
    ErrorCode,
    ExecutionStatus,
    Pose6D,
    PrimitiveTrace,
    TraceHistoryWindow,
)


def main() -> int:
    report = {}
    all_passed = True

    # 1. Config loading & validation for every combination
    cfg_results = {}
    for backend in ("sim_isaaclab", "sim_mujoco", "real_g1"):
        for s2 in ("deepseek", "openai", "local_vllm"):
            for transport in ("stdio", "streamable-http"):
                cfg = load_harness_config(
                    backend=backend, s2_model=s2, mcp_transport=transport
                )
                assert cfg.backend.backend == backend
                assert cfg.s2_model.provider == s2
                assert cfg.mcp.transport == transport
    cfg_results["passed"] = True
    cfg_results["combinations_validated"] = 18
    report["configs"] = cfg_results

    # 2. G1 29-DOF mapping & S0 12-leg isolation check
    mapper = G1JointMapper()
    assert len(LEG_JOINT_NAMES) == 12
    assert len(UPPER_BODY_JOINT_NAMES) == 17
    isolation_blocked = False
    try:
        mapper.validate_upper_body_dict({"left_knee_joint": 0.2})
    except LowerBodyIsolationError:
        isolation_blocked = True
    report["joint_mapping_and_s0_isolation"] = {
        "leg_dof": len(LEG_JOINT_NAMES),
        "upper_body_dof": len(UPPER_BODY_JOINT_NAMES),
        "leg_command_blocked": isolation_blocked,
        "passed": isolation_blocked,
    }
    all_passed = all_passed and isolation_blocked

    # 3. Kp/Kd DDS trajectory tracking error < 0.03 rad
    tracking = run_tracking_verification(mode="mock", threshold_rad=0.03)
    report["dds_tracking"] = tracking
    all_passed = all_passed and bool(tracking["passed"])

    # 4. Dual-sim MJCF + USD camera patching & reprojection error < 1.5 cm
    extrinsics_path = REPO_ROOT / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
    mjcf_in = REPO_ROOT / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"
    with tempfile.TemporaryDirectory() as tmpdir:
        mjcf_out = Path(tmpdir) / "g1_29dof.patched.xml"
        usd_manifest = Path(tmpdir) / "g1_29dof.usd_manifest.json"
        patch_mjcf_with_cameras(mjcf_in, extrinsics_path, mjcf_out)
        # Re-run to verify idempotency
        patch_mjcf_with_cameras(mjcf_in, extrinsics_path, mjcf_out)
        patch_usd_with_cameras("", extrinsics_path, usd_manifest, dry_run=True)
        mj_cams = read_cameras_from_mjcf(mjcf_out, extrinsics_path)
        usd_cams = read_cameras_from_usd_manifest(usd_manifest)
        cam_align = compute_dual_sim_reprojection_error_cm(mj_cams, usd_cams)
    isaac_contract = IsaacLabSimBridge().validate_camera_contract()
    cam_align["cameras_found"] = isaac_contract["cameras_found"]
    report["camera_alignment"] = cam_align
    all_passed = all_passed and bool(cam_align["passed"])

    # 5. MuJoCo Dry-Run Sandbox hard gating
    sandbox = MuJoCoDryRunSandbox(mjcf_path=mjcf_in)
    base = mapper.default_upper_body_pose()
    safe_wp = dict(base)
    safe_wp.update({"right_shoulder_pitch_joint": -0.35, "right_elbow_joint": 0.55})
    safe_res = sandbox.dry_run_waypoints([safe_wp], payload_kg=0.5)

    collision_wp = dict(base)
    collision_wp.update(
        {
            "left_shoulder_pitch_joint": -0.6,
            "left_shoulder_roll_joint": -0.75,
            "left_elbow_joint": 0.5,
            "right_shoulder_pitch_joint": -0.6,
            "right_shoulder_roll_joint": 0.75,
            "right_elbow_joint": 0.5,
        }
    )
    collision_res = sandbox.dry_run_waypoints([collision_wp])

    torque_wp = dict(safe_wp)
    torque_res = sandbox.dry_run_waypoints([torque_wp], payload_kg=3.0)

    # Directly verify >0.12 m CoM horizontal offset gate fires WORKSPACE_OR_COM_LIMIT
    from unittest.mock import patch
    import numpy as np

    com_wp = dict(safe_wp)
    with patch(
        "roboticx_sim_harness.backends.mujoco_sandbox._estimate_com_xy_pelvis",
        return_value=np.array([0.14, 0.0], dtype=np.float64),
    ):
        com_res = sandbox.dry_run_waypoints([com_wp], payload_kg=0.5)

    harness = G1HarnessAPI(sandbox=sandbox)
    reach_trace = harness.move_eef("right", Pose6D(x=0.80, y=-0.15, z=0.25))

    gate_ok = (
        safe_res.passed
        and (not collision_res.passed and collision_res.error_code == ErrorCode.SELF_COLLISION)
        and (not torque_res.passed and torque_res.error_code == ErrorCode.TORQUE_LIMIT_EXCEEDED)
        and (not com_res.passed and com_res.error_code == ErrorCode.WORKSPACE_OR_COM_LIMIT)
        and (reach_trace.status == ExecutionStatus.BLOCKED and reach_trace.error_code == ErrorCode.WORKSPACE_OR_COM_LIMIT)
    )
    report["dry_run_gating"] = {
        "backend": sandbox.backend_name,
        "safe_passed": safe_res.passed,
        "collision_code": collision_res.error_code.value,
        "torque_code": torque_res.error_code.value,
        "com_code": com_res.error_code.value,
        "out_of_reach_code": reach_trace.error_code.value,
        "passed": gate_ok,
    }
    all_passed = all_passed and gate_ok

    # 6. Trace context window image pruning (>3 steps)
    window = TraceHistoryWindow(max_image_steps=3)
    for i in range(6):
        window.append(
            PrimitiveTrace(
                step_index=i + 1,
                primitive_name="scan_environment",
                status=ExecutionStatus.SUCCESS,
                images={"head_rgbd": f"img_{i+1}.png"},
            )
        )
    ctx = window.to_llm_context()
    pruned_ok = (
        all(not item["images"] and item["images_pruned"] for item in ctx[:3])
        and all(bool(item["images"]) and not item["images_pruned"] for item in ctx[3:])
    )
    report["trace_image_pruning"] = {
        "total_steps": len(ctx),
        "retained_image_steps": sum(1 for item in ctx if item["images"]),
        "passed": pruned_ok,
    }
    all_passed = all_passed and pruned_ok

    report["overall_passed"] = all_passed
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
