#!/usr/bin/env python3
"""Quantitative Phase 1 Embodied Core acceptance verifier."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge  # noqa: E402
from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox  # noqa: E402
from roboticx_sim_harness.core.g1_specs import (  # noqa: E402
    G1JointMapper,
    compute_arm_fk_pelvis,
    get_arm_joint_names,
)
from roboticx_sim_harness.core.harness import (  # noqa: E402
    ATOMIC_PRIMITIVE_NAMES,
    G1HarnessAPI,
)
from roboticx_sim_harness.core.perception_stub import (  # noqa: E402
    SceneObjectRecord,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.schemas import (  # noqa: E402
    ErrorCode,
    ExecutionStatus,
    Pose6D,
)
from roboticx_sim_harness.planning.pink_ik import FastAnalytic7DOFIKSolver  # noqa: E402
from roboticx_sim_harness.planning.voxel_planner import (  # noqa: E402
    BoxObstacle,
    PlanningScene,
    SphereObstacle,
    VoxelCollisionAvoidancePlanner,
    VoxelGrid,
    arm_scene_clearance_m,
)


def check_ik_latency_and_accuracy(mapper: G1JointMapper) -> Dict[str, object]:
    solver = FastAnalytic7DOFIKSolver(mapper=mapper)
    rng = np.random.default_rng(123)
    latencies_ms: List[float] = []
    pos_errors_m: List[float] = []
    successes = 0
    total = 50

    for idx in range(total):
        arm = "left" if idx % 2 == 0 else "right"
        names = get_arm_joint_names(arm)  # type: ignore[arg-type]
        q_rand = mapper.default_upper_body_pose()
        q_rand[names[0]] = float(rng.uniform(-1.3, -0.25))
        q_rand[names[1]] = float(
            rng.uniform(0.0, 0.7) if arm == "left" else rng.uniform(-0.7, 0.0)
        )
        q_rand[names[2]] = float(rng.uniform(-0.6, 0.6))
        q_rand[names[3]] = float(rng.uniform(0.3, 1.5))
        target_mat = compute_arm_fk_pelvis(arm, q_rand)["eef"]  # type: ignore[arg-type]
        target_pose = Pose6D.from_matrix(target_mat)

        q_seed = mapper.default_upper_body_pose()
        t0 = time.perf_counter()
        sol = solver.solve(arm, target_pose, q_seed)  # type: ignore[arg-type]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if sol is not None:
            q_eval = mapper.default_upper_body_pose()
            q_eval.update(sol)
            achieved = compute_arm_fk_pelvis(arm, q_eval)["eef"][:3, 3]  # type: ignore[arg-type]
            err = float(np.linalg.norm(achieved - target_pose.position_array()))
            pos_errors_m.append(err)
            if err < 0.02:
                successes += 1

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    max_err_m = float(max(pos_errors_m)) if pos_errors_m else 1.0
    sr = successes / total
    passed = mean_ms < 2.0 and p95_ms < 2.0 and sr >= 0.98
    return {
        "samples": total,
        "success_rate": round(sr, 4),
        "mean_ms": round(mean_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "max_pos_error_m": round(max_err_m, 5),
        "target_ms": 2.0,
        "passed": passed,
    }


def check_obstacle_avoidance(mapper: G1JointMapper) -> Dict[str, object]:
    ik = FastAnalytic7DOFIKSolver(mapper=mapper)
    planner = VoxelCollisionAvoidancePlanner(mapper=mapper, ik_solver=ik, seed=42)
    rng = np.random.default_rng(7)
    successes = 0
    collisions_on_output = 0
    direct_blocked_scenarios = 0
    total = 20

    for idx in range(total):
        arm = "right" if idx % 2 == 0 else "left"
        names = get_arm_joint_names(arm)  # type: ignore[arg-type]
        side = -1.0 if arm == "right" else 1.0

        q_start = mapper.default_upper_body_pose()
        q_start[names[0]] = -0.35
        q_start[names[1]] = side * 0.15
        q_start[names[3]] = 0.70
        q_start_arm = {n: q_start[n] for n in names}
        p_start = compute_arm_fk_pelvis(arm, q_start)["eef"][:3, 3]  # type: ignore[arg-type]

        # Deterministically sample well-posed, non-trivial scenarios:
        # >= 0.18 m separation, valid endpoints (>= 0.025 m clearance), and direct path blocked.
        q_goal_arm: Dict[str, float] = {}
        scene = PlanningScene()
        for _ in range(100):
            q_goal_full = mapper.default_upper_body_pose()
            q_goal_full[names[0]] = float(rng.uniform(-1.35, -0.85))
            q_goal_full[names[1]] = side * float(rng.uniform(0.05, 0.40))
            q_goal_full[names[3]] = float(rng.uniform(0.35, 1.05))
            p_goal = compute_arm_fk_pelvis(arm, q_goal_full)["eef"][:3, 3]  # type: ignore[arg-type]
            if float(np.linalg.norm(p_goal - p_start)) < 0.18:
                continue

            cand_goal_arm = {n: q_goal_full[n] for n in names}
            mid = 0.5 * (p_start + p_goal)
            jx, jy, jz = (
                float(rng.uniform(-0.02, 0.02)),
                float(rng.uniform(-0.02, 0.02)),
                float(rng.uniform(-0.02, 0.02)),
            )
            if idx % 3 == 0:
                cand_scene = PlanningScene(
                    boxes=[
                        BoxObstacle(
                            name=f"box_{idx}",
                            center_xyz=(float(mid[0] + jx), float(mid[1] + jy), float(mid[2] + jz)),
                            half_extents_xyz=(0.04, 0.04, 0.04),
                        )
                    ],
                    clearance_margin_m=0.015,
                )
            elif idx % 3 == 1:
                cand_scene = PlanningScene(
                    spheres=[
                        SphereObstacle(
                            name=f"sph_{idx}",
                            center_xyz=(float(mid[0] + jx), float(mid[1] + jy), float(mid[2] + jz)),
                            radius_m=0.045,
                        )
                    ],
                    clearance_margin_m=0.015,
                )
            else:
                occ = np.zeros((3, 3, 3), dtype=bool)
                occ[1, 1, 1] = True
                grid = VoxelGrid(
                    origin_xyz=(
                        float(mid[0] + jx - 0.06),
                        float(mid[1] + jy - 0.06),
                        float(mid[2] + jz - 0.06),
                    ),
                    voxel_size_m=0.04,
                    occupancy=occ,
                )
                cand_scene = PlanningScene(voxel_grid=grid, clearance_margin_m=0.015)

            cl_s = arm_scene_clearance_m(arm, q_start_arm, q_start, cand_scene)  # type: ignore[arg-type]
            cl_g = arm_scene_clearance_m(arm, cand_goal_arm, q_start, cand_scene)  # type: ignore[arg-type]
            if cl_s < 0.025 or cl_g < 0.025:
                continue

            # Confirm direct joint interpolation is genuinely blocked by the obstacle
            blocked = False
            for alpha in np.linspace(0.1, 0.9, 9):
                q_mid = {
                    n: q_start_arm[n] + float(alpha) * (cand_goal_arm[n] - q_start_arm[n])
                    for n in names
                }
                if arm_scene_clearance_m(arm, q_mid, q_start, cand_scene) < 0.015:  # type: ignore[arg-type]
                    blocked = True
                    break
            if blocked:
                q_goal_arm = cand_goal_arm
                scene = cand_scene
                direct_blocked_scenarios += 1
                break

        res = planner.plan_arm_path(arm, q_start, q_goal_arm, scene)  # type: ignore[arg-type]
        if res.success:
            successes += 1
            for wp in res.waypoints:
                cl = arm_scene_clearance_m(arm, wp, q_start, scene)  # type: ignore[arg-type]
                if cl < 0.0:
                    collisions_on_output += 1
                    break

    sr = successes / total
    passed = sr >= 0.95 and collisions_on_output == 0 and direct_blocked_scenarios == total
    return {
        "scenarios": total,
        "direct_blocked_scenarios": direct_blocked_scenarios,
        "successes": successes,
        "success_rate": round(sr, 4),
        "collisions_on_output": collisions_on_output,
        "target_rate": 0.95,
        "passed": passed,
    }


def check_10_case_gating(mapper: G1JointMapper) -> Dict[str, object]:
    sandbox = MuJoCoDryRunSandbox(mapper=mapper)
    harness = G1HarnessAPI(sandbox=sandbox, mapper=mapper)
    base = mapper.default_upper_body_pose()
    safe_wp = dict(base)
    safe_wp.update({"right_shoulder_pitch_joint": -0.35, "right_elbow_joint": 0.55})

    cases: List[tuple] = []

    # 1. Right arm out-of-reach
    t1 = harness.move_eef("right", Pose6D(x=0.80, y=-0.15, z=0.25))
    cases.append(("right_out_of_reach", t1.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT, t1.status == ExecutionStatus.BLOCKED))

    # 2. Left arm out-of-reach
    t2 = harness.move_eef("left", Pose6D(x=0.80, y=0.15, z=0.25))
    cases.append(("left_out_of_reach", t2.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT, t2.status == ExecutionStatus.BLOCKED))

    # 3. Elbow joint upper limit exceeded
    wp3 = dict(safe_wp)
    wp3["left_elbow_joint"] = 3.2
    d3 = sandbox.dry_run_waypoints([wp3])
    cases.append(("elbow_limit_exceeded", d3.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT, not d3.passed))

    # 4. Waist pitch joint limit exceeded
    wp4 = dict(safe_wp)
    wp4["waist_pitch_joint"] = 1.2
    d4 = sandbox.dry_run_waypoints([wp4])
    cases.append(("waist_limit_exceeded", d4.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT, not d4.passed))

    # 5. Bimanual forearm-to-forearm self-collision
    wp5 = dict(base)
    wp5.update(
        {
            "left_shoulder_pitch_joint": -0.6,
            "left_shoulder_roll_joint": -0.75,
            "left_elbow_joint": 0.5,
            "right_shoulder_pitch_joint": -0.6,
            "right_shoulder_roll_joint": 0.75,
            "right_elbow_joint": 0.5,
        }
    )
    d5 = sandbox.dry_run_waypoints([wp5])
    cases.append(("bimanual_self_collision", d5.error_code, ErrorCode.SELF_COLLISION, not d5.passed))

    # 6. Arm-into-torso self-collision
    wp6 = dict(base)
    wp6.update({"left_shoulder_pitch_joint": -0.2, "left_shoulder_roll_joint": -0.95, "left_elbow_joint": 0.9})
    d6 = sandbox.dry_run_waypoints([wp6])
    cases.append(("arm_torso_collision", d6.error_code, ErrorCode.SELF_COLLISION, not d6.passed))

    # 7. Scene obstacle collision
    eef_r = compute_arm_fk_pelvis("right", safe_wp)["eef"][:3, 3]
    obs_scene = PlanningScene(
        boxes=[BoxObstacle(name="blocking_box", center_xyz=(float(eef_r[0]), float(eef_r[1]), float(eef_r[2])), half_extents_xyz=(0.06, 0.06, 0.06))]
    )
    d7 = sandbox.dry_run_waypoints([safe_wp], scene=obs_scene)
    cases.append(("scene_obstacle_collision", d7.error_code, ErrorCode.SCENE_COLLISION, not d7.passed))

    # 8. Heavy single-arm payload (> 2 kg / torque ratio > 0.90)
    d8 = sandbox.dry_run_waypoints([safe_wp], payload_kg=3.0)
    cases.append(("torque_overload", d8.error_code, ErrorCode.TORQUE_LIMIT_EXCEEDED, not d8.passed))

    # 9. Horizontal CoM offset > 0.12 m
    with patch(
        "roboticx_sim_harness.backends.mujoco_sandbox._estimate_com_xy_pelvis",
        return_value=np.array([0.145, 0.0], dtype=np.float64),
    ):
        d9 = sandbox.dry_run_waypoints([safe_wp], payload_kg=0.5)
    cases.append(("com_offset_limit", d9.error_code, ErrorCode.WORKSPACE_OR_COM_LIMIT, not d9.passed))

    # 10. Direct S0 leg joint command
    d10 = sandbox.dry_run_waypoints([{"left_knee_joint": 0.25}])
    cases.append(("s0_leg_isolation", d10.error_code, ErrorCode.LOWER_BODY_ISOLATION_VIOLATION, not d10.passed))

    blocked_ok = sum(1 for _, got, exp, blocked in cases if blocked and got == exp)
    rate = blocked_ok / len(cases)
    return {
        "total_cases": len(cases),
        "intercepted_correctly": blocked_ok,
        "interception_rate": round(rate, 4),
        "details": [
            {"case": name, "got": got.value, "expected": exp.value, "ok": bool(blocked and got == exp)}
            for name, got, exp, blocked in cases
        ],
        "passed": blocked_ok == 10,
    }


def check_force_guard(mapper: G1JointMapper) -> Dict[str, object]:
    bridge = UnitreeDDSBridge(mode="mock", mapper=mapper)
    harness = G1HarnessAPI(dds_bridge=bridge, mapper=mapper)
    q_init = mapper.default_upper_body_pose()
    q_init.update({"right_shoulder_pitch_joint": -0.30, "right_elbow_joint": 1.30})
    bridge.send_upper_body_target(q_init, duration_s=0.8, target_weight=1.0)
    start_eef = harness.get_robot_state().right_eef_pose_pelvis
    assert start_eef is not None
    wall_x = start_eef.x + 0.04
    bridge.set_mock_contact_wall(
        arm="right",
        wall_point_pelvis=[wall_x, start_eef.y, start_eef.z],
        wall_normal_pelvis=[-1.0, 0.0, 0.0],
        stiffness_n_per_m=2000.0,
    )
    trace = harness.move_along_axis(
        arm="right",
        axis="+x",
        distance_m=0.09,
        step_size_m=0.008,
        stop_on_force_n=12.0,
    )
    traveled = float(trace.metrics["traveled_distance_m"])
    force_n = float(trace.metrics["contact_force_n"])
    triggered = trace.error_code == ErrorCode.FORCE_GUARD_TRIGGERED
    bounded = 0.030 <= traveled <= 0.065
    return {
        "wall_offset_m": 0.04,
        "traveled_distance_m": traveled,
        "contact_force_n": force_n,
        "force_guard_triggered": triggered,
        "passed": triggered and force_n >= 12.0 and bounded,
    }


def check_all_16_primitives(mapper: G1JointMapper) -> Dict[str, object]:
    provider = SimScenePerceptionProvider(
        objects=[
            SceneObjectRecord(
                object_id="mug_01",
                label="ceramic mug",
                pose_pelvis=Pose6D(x=0.35, y=0.16, z=0.22),
                occlusion_ratio=0.15,
                pose_uncertainty_m=0.008,
                affordance_type="grasp",
                hinge_pivot_pelvis=(0.30, 0.30, 0.22),
                hinge_axis_pelvis=(0.0, 0.0, 1.0),
            )
        ]
    )
    harness = G1HarnessAPI(mapper=mapper, perception_provider=provider)
    missing = [name for name in ATOMIC_PRIMITIVE_NAMES if not hasattr(harness, name)]
    return {
        "primitives_count": len(ATOMIC_PRIMITIVE_NAMES),
        "missing_methods": missing,
        "passed": len(ATOMIC_PRIMITIVE_NAMES) == 16 and not missing,
    }


def main() -> int:
    mapper = G1JointMapper()
    ik_res = check_ik_latency_and_accuracy(mapper)
    obs_res = check_obstacle_avoidance(mapper)
    gate_res = check_10_case_gating(mapper)
    force_res = check_force_guard(mapper)
    prim_res = check_all_16_primitives(mapper)
    overall = all(
        bool(r["passed"]) for r in (ik_res, obs_res, gate_res, force_res, prim_res)
    )
    report = {
        "ik_benchmark": ik_res,
        "voxel_obstacle_avoidance": obs_res,
        "safety_gating_10_cases": gate_res,
        "force_guard_move_along_axis": force_res,
        "atomic_primitives": prim_res,
        "overall_passed": overall,
    }
    print(json.dumps(report, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
