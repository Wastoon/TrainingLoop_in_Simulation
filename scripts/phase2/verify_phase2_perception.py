#!/usr/bin/env python3
"""Quantitative Phase 2 Open Perception & Active Wrist-Camera Vision verifier."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge  # noqa: E402
from roboticx_sim_harness.core.g1_specs import G1JointMapper  # noqa: E402
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.schemas import ErrorCode, ExecutionStatus, Pose6D  # noqa: E402
from roboticx_sim_harness.perception import (  # noqa: E402
    SyntheticObject,
    SyntheticRGBDScene,
    create_perception_pipeline,
    run_active_vision_refinement,
)


def _make_10_unseen_objects() -> List[SyntheticObject]:
    return [
        SyntheticObject("mug_01", "ceramic mug", "drinkware", Pose6D(x=0.48, y=0.16, z=0.28), (0.08, 0.08, 0.10), "cylinder", (220, 80, 60)),
        SyntheticObject("bottle_02", "water bottle", "drinkware", Pose6D(x=0.56, y=-0.12, z=0.32), (0.07, 0.07, 0.18), "cylinder", (60, 140, 230)),
        SyntheticObject("cereal_03", "cereal box", "food", Pose6D(x=0.64, y=0.05, z=0.30), (0.07, 0.13, 0.18), "box", (230, 190, 60)),
        SyntheticObject("apple_04", "red apple", "produce", Pose6D(x=0.45, y=-0.04, z=0.29), (0.075, 0.075, 0.075), "sphere", (210, 40, 40)),
        SyntheticObject("spray_05", "spray bottle", "cleaning", Pose6D(x=0.60, y=0.22, z=0.29), (0.075, 0.075, 0.16), "cylinder", (90, 200, 150)),
        SyntheticObject("stapler_06", "office stapler", "stationery", Pose6D(x=0.44, y=0.04, z=0.26), (0.12, 0.05, 0.055), "box", (110, 110, 130)),
        SyntheticObject("tape_07", "tape roll", "stationery", Pose6D(x=0.52, y=-0.22, z=0.25), (0.09, 0.09, 0.05), "cylinder", (200, 160, 100)),
        SyntheticObject("can_08", "coffee can", "food", Pose6D(x=0.58, y=0.12, z=0.28), (0.085, 0.085, 0.13), "cylinder", (140, 90, 60)),
        SyntheticObject("tool_09", "screwdriver box", "tool", Pose6D(x=0.50, y=0.02, z=0.27), (0.11, 0.08, 0.06), "box", (240, 130, 40)),
        SyntheticObject("pitcher_10", "small pitcher", "kitchenware", Pose6D(x=0.62, y=-0.08, z=0.29), (0.09, 0.09, 0.14), "cylinder", (180, 180, 210)),
    ]


def check_10_unseen_objects(mapper: G1JointMapper) -> Dict[str, object]:
    objects = _make_10_unseen_objects()
    errors_cm: Dict[str, float] = {}

    for obj in objects:
        # Render each unseen object cleanly in head_rgbd (no self-intersections)
        scene = SyntheticRGBDScene(
            objects=[obj], render_scale=0.35, depth_noise_std_m=0.0015, seed=42
        )
        bridge = UnitreeDDSBridge(mode="mock", mapper=mapper)
        pipeline = create_perception_pipeline(
            mode="synthetic",
            scene=scene,
            q_provider=lambda b=bridge: b.get_lowstate()["upper_body_q"],
        )
        harness = G1HarnessAPI(
            dds_bridge=bridge, perception_provider=pipeline, mapper=mapper
        )
        trace = harness.locate_object_3d(obj.label, prefer_cameras=["head_rgbd"])
        if "detection" not in trace.arguments:
            errors_cm[obj.object_id] = 999.0
            continue
        est = Pose6D(**trace.arguments["detection"]["pose_pelvis"])
        err_cm = float(np.linalg.norm(est.position_array() - obj.pose_pelvis.position_array()) * 100.0)
        errors_cm[obj.object_id] = round(err_cm, 4)

    max_err = max(errors_cm.values())
    mean_err = float(np.mean(list(errors_cm.values())))
    under_2cm = sum(1 for v in errors_cm.values() if v < 2.0)
    return {
        "total_objects": len(objects),
        "under_2cm_count": under_2cm,
        "mean_error_cm": round(mean_err, 4),
        "max_error_cm": round(max_err, 4),
        "threshold_cm": 2.0,
        "per_object_error_cm": errors_cm,
        "passed": under_2cm == len(objects) and max_err < 2.0,
    }


def check_active_vision_occlusion(mapper: G1JointMapper) -> Dict[str, object]:
    scenarios = [
        {
            "name": "left_side_occluded_mug",
            "target": SyntheticObject(
                "occ_mug", "ceramic mug", "drinkware", Pose6D(x=0.45, y=0.14, z=0.22), (0.08, 0.08, 0.11), "cylinder", (220, 80, 60)
            ),
            # Foreground box between head camera [0.06, 0, 0.464] and target, shifted slightly right/center
            # so head view loses >65% of the mug while left wrist camera peeks around cleanly.
            "occluder": SyntheticObject(
                "wall_l", "occluder box", "obstacle", Pose6D(x=0.31, y=0.075, z=0.31), (0.04, 0.09, 0.12), "box", (90, 90, 90), is_occluder=True
            ),
        },
        {
            "name": "right_side_occluded_bottle",
            "target": SyntheticObject(
                "occ_bottle", "water bottle", "drinkware", Pose6D(x=0.46, y=-0.14, z=0.22), (0.075, 0.075, 0.13), "cylinder", (60, 140, 230)
            ),
            "occluder": SyntheticObject(
                "wall_r", "occluder box", "obstacle", Pose6D(x=0.31, y=-0.075, z=0.31), (0.04, 0.09, 0.12), "box", (90, 90, 90), is_occluder=True
            ),
        },
    ]

    results: List[Dict[str, object]] = []
    all_ok = True
    for sc in scenarios:
        target: SyntheticObject = sc["target"]  # type: ignore[assignment]
        occluder: SyntheticObject = sc["occluder"]  # type: ignore[assignment]
        scene = SyntheticRGBDScene(
            objects=[occluder, target], render_scale=0.35, depth_noise_std_m=0.001, seed=11
        )
        bridge = UnitreeDDSBridge(mode="mock", mapper=mapper)
        pipeline = create_perception_pipeline(
            mode="synthetic",
            scene=scene,
            q_provider=lambda b=bridge: b.get_lowstate()["upper_body_q"],
        )
        harness = G1HarnessAPI(
            dds_bridge=bridge, perception_provider=pipeline, mapper=mapper
        )

        outcome = run_active_vision_refinement(
            harness=harness,
            pipeline=pipeline,
            object_query=target.label,
            inspect_distance_m=0.20,
            inspect_elevation_deg=18.0,
            inspect_azimuth_deg=48.0,
        )
        init_err_cm = float(
            np.linalg.norm(
                outcome["initial_pose"].position_array() - target.pose_pelvis.position_array()
            )
            * 100.0
        )
        ref_err_cm = float(
            np.linalg.norm(
                outcome["refined_pose"].position_array() - target.pose_pelvis.position_array()
            )
            * 100.0
        )
        reduction = (init_err_cm - ref_err_cm) / max(init_err_cm, 1e-6)
        ok = (
            bool(outcome["triggered"])
            and outcome["initial_occlusion_ratio"] > 0.50
            and outcome["inspect_status"] == ExecutionStatus.SUCCESS.value
            and reduction >= 0.50
            and ref_err_cm < 2.0
        )
        all_ok = all_ok and ok
        results.append(
            {
                "scenario": sc["name"],
                "triggered": outcome["triggered"],
                "inspect_arm": outcome.get("inspect_arm"),
                "inspect_status": outcome.get("inspect_status"),
                "initial_occlusion_ratio": outcome["initial_occlusion_ratio"],
                "refined_occlusion_ratio": outcome["refined_occlusion_ratio"],
                "initial_error_cm": round(init_err_cm, 4),
                "refined_error_cm": round(ref_err_cm, 4),
                "error_reduction_pct": round(reduction * 100.0, 2),
                "passed": ok,
            }
        )

    return {
        "scenarios": results,
        "target_error_reduction_pct": 50.0,
        "passed": all_ok,
    }


def check_affordance_and_hinge(mapper: G1JointMapper) -> Dict[str, object]:
    drawer = SyntheticObject(
        "cabinet_handle_01",
        "cabinet door handle",
        "articulated",
        Pose6D(x=0.48, y=-0.12, z=0.25),
        (0.04, 0.12, 0.04),
        "box",
        (160, 160, 170),
        affordance_type="door_arc_grasp",
        hinge_pivot_pelvis=(0.48, -0.35, 0.25),
        hinge_axis_pelvis=(0.0, 0.0, 1.0),
    )
    scene = SyntheticRGBDScene(objects=[drawer], render_scale=0.35, depth_noise_std_m=0.001, seed=5)
    bridge = UnitreeDDSBridge(mode="mock", mapper=mapper)
    pipeline = create_perception_pipeline(
        mode="synthetic", scene=scene, q_provider=lambda: bridge.get_lowstate()["upper_body_q"]
    )
    harness = G1HarnessAPI(dds_bridge=bridge, perception_provider=pipeline, mapper=mapper)
    trace = harness.detect_affordance("cabinet_handle_01", task_hint="open")
    aff = trace.arguments.get("affordance", {})
    ok = (
        trace.status == ExecutionStatus.SUCCESS
        and len(aff.get("candidates", [])) >= 2
        and aff.get("hinge_pivot_pelvis") is not None
        and aff.get("hinge_axis_pelvis") is not None
    )
    return {
        "candidate_count": len(aff.get("candidates", [])),
        "top_affordance": aff.get("candidates", [{}])[0].get("affordance_type"),
        "has_hinge_metadata": aff.get("hinge_pivot_pelvis") is not None,
        "passed": ok,
    }


def main() -> int:
    mapper = G1JointMapper()
    unseen = check_10_unseen_objects(mapper)
    active = check_active_vision_occlusion(mapper)
    afford = check_affordance_and_hinge(mapper)
    overall = bool(unseen["passed"]) and bool(active["passed"]) and bool(afford["passed"])
    report = {
        "unseen_10_objects_3d_localization": unseen,
        "active_vision_occlusion_refinement": active,
        "affordance_and_hinge": afford,
        "overall_passed": overall,
    }
    print(json.dumps(report, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
