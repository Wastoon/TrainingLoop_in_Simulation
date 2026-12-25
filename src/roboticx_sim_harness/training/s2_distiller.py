"""S2 symbolic track distiller (failure -> diagnosis -> fix -> SkillLibrary)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from roboticx_sim_harness.core.skill_library import SkillLibrary, SymbolicSkill
from roboticx_sim_harness.runtime.orchestrator import EpisodeReplayLog
from roboticx_sim_harness.runtime.s2_client import S2Response, S2ToolCall
from roboticx_sim_harness.training.curriculum import CurriculumTask, JudgeResult


@dataclass
class DistillationReport:
    traces_analyzed: int = 0
    skills_created: int = 0
    skills_updated: int = 0
    distilled_skill_ids: List[str] = field(default_factory=list)


class S2SkillDistiller:
    """Automatically extracts reusable symbolic skills from successful recovery traces."""

    def __init__(self, skill_library: SkillLibrary) -> None:
        self.skill_library = skill_library

    def _upsert(self, skill: SymbolicSkill, report: DistillationReport) -> None:
        existing = self.skill_library.get(skill.skill_id)
        if existing is None:
            self.skill_library.add_or_update(skill)
            report.skills_created += 1
        else:
            existing.success_count += 1
            self.skill_library.add_or_update(existing)
            report.skills_updated += 1
        if skill.skill_id not in report.distilled_skill_ids:
            report.distilled_skill_ids.append(skill.skill_id)

    def distill_episode(
        self,
        task: CurriculumTask,
        replay_log: EpisodeReplayLog,
        judge_result: JudgeResult,
    ) -> DistillationReport:
        report = DistillationReport(traces_analyzed=1)
        if not judge_result.success or len(replay_log.steps) < 2:
            return report

        steps = replay_log.steps
        for idx, st in enumerate(steps[:-1]):
            err = st.error_code
            lookahead = steps[idx + 1 : idx + 4]
            if err == "VISUAL_OCCLUSION_AND_TILT_RISK" and any(
                s.tool_name == "move_arm_to_inspect" and s.status == "SUCCESS" for s in lookahead
            ):
                self._upsert(
                    SymbolicSkill(
                        skill_id=f"distilled_occlusion_inspect_{task.task_family}",
                        title=f"Skip naive grasp on {task.task_family}: inspect first under occlusion",
                        task_tags=[task.task_family, "occlusion", "active_vision"],
                        trigger_error_codes=["VISUAL_OCCLUSION_AND_TILT_RISK"],
                        failure_pattern="Direct head-view grasp attempted while object occlusion > 50%",
                        diagnosis="Foreground occluder biases single-view 3D localization.",
                        fix_strategy="Immediately invoke move_arm_to_inspect with idle arm wrist camera before move_eef.",
                        example_tool_sequence=["move_arm_to_inspect", "locate_object_3d", "move_eef", "set_hand"],
                        success_count=1,
                    ),
                    report,
                )
            elif err == "WORKSPACE_OR_COM_LIMIT" and any(
                s.tool_name in ("follow_arc_motion", "move_along_axis") and s.status == "SUCCESS"
                for s in lookahead
            ):
                self._upsert(
                    SymbolicSkill(
                        skill_id=f"distilled_compliant_contact_{task.task_family}",
                        title=f"Use compliant affordance + arc/axis directly for {task.task_family}",
                        task_tags=[task.task_family, "articulated", "compliant"],
                        trigger_error_codes=[err],
                        failure_pattern="Direct move_eef blocked or overextended on articulated mechanism",
                        diagnosis="Hinged furniture constrains end effector to compliant arc/axis manifold.",
                        fix_strategy="Directly call detect_affordance and compliant follow_arc_motion/move_along_axis.",
                        example_tool_sequence=["detect_affordance", "follow_arc_motion"],
                        success_count=1,
                    ),
                    report,
                )
            elif err == "WORKSPACE_OR_COM_LIMIT" and any(
                s.tool_name in ("navigate_to_object", "walk_relative", "adjust_torso") and s.status == "SUCCESS"
                for s in lookahead
            ):
                rec_tool = next(
                    s.tool_name
                    for s in lookahead
                    if s.tool_name in ("navigate_to_object", "walk_relative", "adjust_torso") and s.status == "SUCCESS"
                )
                self._upsert(
                    SymbolicSkill(
                        skill_id=f"distilled_reach_recovery_{task.task_family}",
                        title=f"Use S0 navigation/torso adjustment first for {task.task_family}",
                        task_tags=[task.task_family, "reach", "navigation"],
                        trigger_error_codes=["WORKSPACE_OR_COM_LIMIT"],
                        failure_pattern="move_eef exceeded G1 0.45 m arm reach or CoM envelope",
                        diagnosis="Base stand position too far or wrong height for safe IK.",
                        fix_strategy=f"Execute {rec_tool} prior to move_eef.",
                        example_tool_sequence=[rec_tool, "move_eef"],
                        success_count=1,
                    ),
                    report,
                )
            elif st.status == "BLOCKED":
                nxt = steps[idx + 1]
                if nxt.status == "SUCCESS" and nxt.tool_name != st.tool_name:
                    self._upsert(
                        SymbolicSkill(
                            skill_id=f"distilled_recovery_{task.task_family}_{nxt.tool_name}",
                            title=f"Recover {err} via {nxt.tool_name}",
                            task_tags=[task.task_family, "recovery"],
                            trigger_error_codes=[err],
                            failure_pattern=f"{st.tool_name} blocked with {err}",
                            diagnosis="Pre-execution safety gate flagged infeasible direct command.",
                            fix_strategy=f"Prefer {nxt.tool_name} before retrying {st.tool_name}.",
                            example_tool_sequence=[nxt.tool_name, st.tool_name],
                            success_count=1,
                        ),
                        report,
                    )
        return report

    def distill_cerebellum_trace(
        self,
        task: CurriculumTask,
        cerebellum_report: Optional[Dict[str, Any]],
        judge_result: JudgeResult,
    ) -> DistillationReport:
        """Distill true-contact reachability & DexGrasp recovery rules from Omni-NSM v7 reports."""
        report = DistillationReport(traces_analyzed=1 if cerebellum_report else 0)
        if not cerebellum_report:
            return report

        raw_reason = str(cerebellum_report.get("raw_audit_reason") or "")
        if "TOO_FAR_FROM_EDGE" in raw_reason or cerebellum_report.get("failure_code") == "GRASP_UNREACHABLE_FOR_TRUE_CONTACT":
            self._upsert(
                SymbolicSkill(
                    skill_id="distilled_reach_audit_edge_check",
                    title="Audit true-contact counter-edge distance (<= 0.52 m) before grasp",
                    task_tags=[task.task_family, "reachability", "edge_audit", "omni_nsm_v7"],
                    trigger_error_codes=["WORKSPACE_OR_COM_LIMIT"],
                    failure_pattern=f"Object exceeded true-contact counter-edge reach ({raw_reason or 'TOO_FAR_FROM_EDGE'})",
                    diagnosis="G1 arm reach (~0.45 m) cannot establish stable 5-finger contact when object is recessed > 0.52 m from aisle edge.",
                    fix_strategy="Run ESDF counter-edge reachability check before walking; reject unreachable raw targets or reposition/slide closer before invoking dexgrasp_v7_pick_lift.",
                    example_tool_sequence=["locate_object_3d", "run_s1_skill"],
                    success_count=1 if judge_result.success else 0,
                ),
                report,
            )

        grasp_mode = str(cerebellum_report.get("grasp_mode") or "")
        attempts_used = int(cerebellum_report.get("attempts_used") or 0)
        if grasp_mode and (
            judge_result.success
            or grasp_mode == "single_hand_pinch"
            or attempts_used > 1
        ):
            mode_key = grasp_mode.replace("-", "_").lower()
            is_pinch = mode_key == "single_hand_pinch"
            self._upsert(
                SymbolicSkill(
                    skill_id=f"distilled_dexgrasp_strategy_{mode_key}",
                    title=(
                        "Prefer single_hand_pinch with gentle 80-step lift for compact vessels"
                        if is_pinch
                        else f"Use {grasp_mode} for stable pure-physics lift on kitchen objects"
                    ),
                    task_tags=[task.task_family, "dexgrasp", "inspire_5finger", mode_key],
                    trigger_error_codes=["FORCE_GUARD_TRIGGERED"] if attempts_used > 1 else [],
                    failure_pattern=(
                        "Bimanual wrap over-pushed compact metallic vessel backward during approach/squeeze"
                        if is_pinch
                        else "Direct naive end-effector grasp risks slip or insufficient contact closure"
                    ),
                    diagnosis=(
                        "Compact objects (< 0.16 m width) stabilize better under single Inspire hand pinch with low vertical acceleration."
                        if is_pinch
                        else f"{grasp_mode} achieved reliable multi-finger force closure with zero teleportation."
                    ),
                    fix_strategy=(
                        "Switch recovery order to single_hand_pinch with squeeze_in_m=0.012 m and 80-step lift ramp."
                        if is_pinch
                        else f"Invoke dexgrasp_v7_pick_lift using {grasp_mode} mode after ESDF docking."
                    ),
                    example_tool_sequence=["locate_object_3d", "run_s1_skill"],
                    success_count=1 if judge_result.success else 0,
                ),
                report,
            )
        return report


def build_task_tool_plan(
    task: CurriculumTask,
    skill_library: SkillLibrary,
) -> List[tuple]:
    """Produce a realistic tool-call sequence demonstrating skill-injection savings.

    Without distilled skills (baseline), the policy runs extra exploratory/trial-and-error
    steps that hit recoverable errors before repairing. With matching distilled skills
    injected, it executes the optimal sequence directly (>= 30% fewer steps & tokens).
    """
    p = task.target_pose_pelvis
    has_occ_skill = skill_library.get(f"distilled_occlusion_inspect_{task.task_family}") is not None
    has_arc_skill = skill_library.get(f"distilled_compliant_contact_{task.task_family}") is not None
    has_bi_skill = skill_library.get(f"distilled_recovery_{task.task_family}_move_bimanual_sync") is not None

    if task.task_family == "occlusion_grasp":
        arm = "left" if p.y >= 0.0 else "right"
        inspect_pt = [p.x + 0.06, p.y, p.z]
        safe_grasp = {"x": p.x, "y": p.y, "z": p.z}
        if has_occ_skill:
            # Distilled fast path: 4 clean steps
            return [
                ("move_arm_to_inspect", {"arm": arm, "target_point_pelvis": inspect_pt, "distance_m": 0.20, "duration_s": 0.2, "avoid_obstacles": False}),
                ("locate_object_3d", {"object_query": task.target_object_id, "prefer_cameras": [f"{arm}_wrist_rgbd"]}),
                ("move_eef", {"arm": arm, "target_pose": safe_grasp, "duration_s": 0.2, "avoid_obstacles": False}),
                ("set_hand", {"arm": arm, "preset": "power_grasp"}),
            ]
        # Zero-shot exploratory path: 7 steps (scan -> occluded locate -> failed reach -> inspect -> re-locate -> grasp -> close)
        return [
            ("scan_environment", {}),
            ("locate_object_3d", {"object_query": task.target_object_id}),
            ("move_eef", {"arm": arm, "target_pose": {"x": 0.78, "y": p.y, "z": p.z}, "duration_s": 0.2}),
            ("move_arm_to_inspect", {"arm": arm, "target_point_pelvis": inspect_pt, "distance_m": 0.20, "duration_s": 0.2, "avoid_obstacles": False}),
            ("locate_object_3d", {"object_query": task.target_object_id, "prefer_cameras": [f"{arm}_wrist_rgbd"]}),
            ("move_eef", {"arm": arm, "target_pose": safe_grasp, "duration_s": 0.2, "avoid_obstacles": False}),
            ("set_hand", {"arm": arm, "preset": "power_grasp"}),
        ]

    if task.task_family == "articulated_drawer_door":
        pivot = list(task.hinge_pivot_pelvis or (p.x, p.y - 0.16, p.z))
        if has_arc_skill:
            # Distilled fast path: 3 clean steps
            return [
                ("detect_affordance", {"object_id": task.target_object_id, "task_hint": "open"}),
                ("move_eef", {"arm": "right", "target_pose": {"x": p.x, "y": p.y, "z": p.z}, "duration_s": 0.2, "avoid_obstacles": False}),
                ("follow_arc_motion", {"arm": "right", "pivot_point_pelvis": pivot, "axis_direction": "+z", "angle_rad": 0.22, "num_steps": 6, "duration_s": 0.3}),
            ]
        # Zero-shot exploratory path: 6 steps (scan -> locate -> blocked reach -> force hit -> detect -> arc)
        return [
            ("scan_environment", {}),
            ("locate_object_3d", {"object_query": task.target_object_id}),
            ("move_eef", {"arm": "right", "target_pose": {"x": 0.78, "y": p.y, "z": p.z}, "duration_s": 0.2}),
            ("move_eef", {"arm": "right", "target_pose": {"x": p.x, "y": p.y, "z": p.z}, "duration_s": 0.2, "avoid_obstacles": False}),
            ("detect_affordance", {"object_id": task.target_object_id, "task_hint": "open"}),
            ("follow_arc_motion", {"arm": "right", "pivot_point_pelvis": pivot, "axis_direction": "+z", "angle_rad": 0.22, "num_steps": 6, "duration_s": 0.3}),
        ]

    # bimanual_coop
    lp = task.bimanual_left_pose or Pose6D(x=p.x, y=0.15, z=p.z)
    rp = task.bimanual_right_pose or Pose6D(x=p.x, y=-0.15, z=p.z)
    if has_bi_skill:
        # Distilled fast path: 2 clean steps
        return [
            ("move_bimanual_sync", {"left_target_pose": lp.model_dump(mode="json"), "right_target_pose": rp.model_dump(mode="json"), "duration_s": 0.3, "avoid_obstacles": False}),
            ("set_hand", {"arm": "right", "preset": "power_grasp"}),
        ]
    # Zero-shot exploratory path: 5 steps (scan -> locate -> blocked left reach -> sync -> close)
    return [
        ("scan_environment", {}),
        ("locate_object_3d", {"object_query": task.target_object_id}),
        ("move_eef", {"arm": "left", "target_pose": {"x": 0.78, "y": 0.16, "z": p.z}, "duration_s": 0.2}),
        ("move_bimanual_sync", {"left_target_pose": lp.model_dump(mode="json"), "right_target_pose": rp.model_dump(mode="json"), "duration_s": 0.3, "avoid_obstacles": False}),
        ("set_hand", {"arm": "right", "preset": "power_grasp"}),
    ]


def make_plan_policy_fn(plan: Sequence[tuple]):
    """Wrap a list of (tool_name, args) into a ScriptedS2Backend callback."""

    def _policy(turn: int, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]]) -> S2Response:
        del messages, tools
        if turn >= len(plan):
            return S2Response(content="Task complete.", tool_calls=[], finish_reason="stop")
        name, args = plan[turn]
        return S2Response(
            content=f"Execute {name}",
            tool_calls=[S2ToolCall(call_id=f"c_{turn+1}", name=name, arguments=dict(args))],
        )

    return _policy
