"""Open-world curriculum generator and automatic task success judge."""

from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.perception_stub import SceneObjectRecord
from roboticx_sim_harness.core.schemas import Pose6D
from roboticx_sim_harness.runtime.orchestrator import EpisodeReplayLog

TaskFamily = Literal["occlusion_grasp", "articulated_drawer_door", "bimanual_coop"]
SplitName = Literal["train", "heldout"]

TASK_FAMILIES: Tuple[TaskFamily, ...] = (
    "occlusion_grasp",
    "articulated_drawer_door",
    "bimanual_coop",
)


class CurriculumTask(BaseModel):
    """Randomized single task instance across 3 G1 manipulation families."""

    task_id: str
    task_family: TaskFamily
    split: SplitName
    instruction: str
    target_object_id: str
    target_label: str
    target_pose_pelvis: Pose6D
    occluded: bool = False
    occlusion_ratio: float = 0.0
    requires_navigation: bool = False
    hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None
    hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None
    bimanual_left_pose: Optional[Pose6D] = None
    bimanual_right_pose: Optional[Pose6D] = None
    inject_failure: bool = False
    expected_tools: List[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    """Automatic pass/fail & safety outcome for a completed curriculum episode."""

    task_id: str
    success: bool
    score: float
    reason: str
    safety_violations: int = 0
    reached_goal: bool = False


class OpenWorldCurriculumGenerator:
    """Deterministic curriculum generator with disjoint train and held-out seeds."""

    def __init__(self, seed: int = 42) -> None:
        self.base_seed = int(seed)

    def _rng_for_split(self, split: SplitName, extra_offset: int = 0) -> np.random.Generator:
        offset = 0 if split == "train" else 100_000
        return np.random.default_rng(self.base_seed + offset + extra_offset)

    def generate_task(
        self,
        index: int,
        split: SplitName = "train",
        task_family: Optional[TaskFamily] = None,
        inject_failure: bool = False,
    ) -> CurriculumTask:
        rng = self._rng_for_split(split, extra_offset=index * 17)
        family: TaskFamily = (
            task_family
            if task_family is not None
            else TASK_FAMILIES[index % len(TASK_FAMILIES)]
        )
        prefix = "tr" if split == "train" else "ho"
        task_id = f"{prefix}_{family}_{index:03d}"

        if family == "occlusion_grasp":
            side = 1.0 if (index % 2 == 0) else -1.0
            obj_x = float(rng.uniform(0.32, 0.36))
            obj_y = side * float(rng.uniform(0.14, 0.18))
            obj_z = float(rng.uniform(0.18, 0.24))
            occ_ratio = float(rng.uniform(0.60, 0.80))
            return CurriculumTask(
                task_id=task_id,
                task_family=family,
                split=split,
                instruction=f"Locate the occluded mug {task_id}, inspect it, and grasp it safely.",
                target_object_id=f"mug_{prefix}_{index:03d}",
                target_label="ceramic mug",
                target_pose_pelvis=Pose6D(x=obj_x, y=obj_y, z=obj_z),
                occluded=True,
                occlusion_ratio=round(occ_ratio, 3),
                requires_navigation=False,
                inject_failure=inject_failure,
                expected_tools=["locate_object_3d", "move_arm_to_inspect", "move_eef", "set_hand"],
            )

        if family == "articulated_drawer_door":
            door_x = float(rng.uniform(0.31, 0.34))
            door_y = -float(rng.uniform(0.14, 0.17))
            door_z = float(rng.uniform(0.18, 0.23))
            pivot_y = door_y - float(rng.uniform(0.15, 0.19))
            return CurriculumTask(
                task_id=task_id,
                task_family=family,
                split=split,
                instruction=f"Open the articulated cabinet door {task_id} with compliant arc motion.",
                target_object_id=f"door_{prefix}_{index:03d}",
                target_label="cabinet door handle",
                target_pose_pelvis=Pose6D(x=door_x, y=door_y, z=door_z),
                occluded=False,
                occlusion_ratio=0.10,
                hinge_pivot_pelvis=(door_x, pivot_y, door_z),
                hinge_axis_pelvis=(0.0, 0.0, 1.0),
                inject_failure=inject_failure,
                expected_tools=["detect_affordance", "move_eef", "follow_arc_motion"],
            )

        # bimanual_coop
        box_x = float(rng.uniform(0.30, 0.34))
        box_z = float(rng.uniform(0.18, 0.23))
        half_w = float(rng.uniform(0.14, 0.17))
        return CurriculumTask(
            task_id=task_id,
            task_family=family,
            split=split,
            instruction=f"Coordinate both arms to flank and lift box {task_id}.",
            target_object_id=f"box_{prefix}_{index:03d}",
            target_label="carry box",
            target_pose_pelvis=Pose6D(x=box_x, y=0.0, z=box_z),
            bimanual_left_pose=Pose6D(x=box_x, y=half_w, z=box_z),
            bimanual_right_pose=Pose6D(x=box_x, y=-half_w, z=box_z),
            inject_failure=inject_failure,
            expected_tools=["move_bimanual_sync", "set_hand"],
        )

    def generate_batch(
        self,
        num_tasks: int,
        split: SplitName = "train",
        inject_failure_rate: float = 0.0,
    ) -> List[CurriculumTask]:
        rng = self._rng_for_split(split, extra_offset=999_999)
        tasks: List[CurriculumTask] = []
        for idx in range(num_tasks):
            fail = bool(rng.random() < inject_failure_rate)
            tasks.append(self.generate_task(idx, split=split, inject_failure=fail))
        return tasks

    @staticmethod
    def build_perception_objects(task: CurriculumTask) -> List[SceneObjectRecord]:
        return [
            SceneObjectRecord(
                object_id=task.target_object_id,
                label=task.target_label,
                pose_pelvis=task.target_pose_pelvis,
                occlusion_ratio=task.occlusion_ratio,
                pose_uncertainty_m=0.042 if task.occluded else 0.008,
                affordance_type=(
                    "door_arc_grasp" if task.task_family == "articulated_drawer_door" else "grasp"
                ),
                hinge_pivot_pelvis=task.hinge_pivot_pelvis,
                hinge_axis_pelvis=task.hinge_axis_pelvis,
            )
        ]


class AutomaticTaskJudge:
    """Evaluates episode completion, core primitive success, and S0 safety isolation."""

    def evaluate(
        self,
        task: CurriculumTask,
        harness: G1HarnessAPI,
        replay_log: EpisodeReplayLog,
    ) -> JudgeResult:
        lowstate = harness.dds_bridge.get_lowstate()
        leg_violations = sum(1 for v in lowstate["leg_q"].values() if abs(v) > 1e-6)
        safety_violations = leg_violations
        if task.inject_failure:
            return JudgeResult(
                task_id=task.task_id,
                success=False,
                score=0.0,
                reason="Injected failure episode rejected by automatic judge.",
                safety_violations=safety_violations,
                reached_goal=False,
            )

        if leg_violations > 0:
            return JudgeResult(
                task_id=task.task_id,
                success=False,
                score=0.0,
                reason=f"S0 lower-body isolation violated ({leg_violations} leg joints moved).",
                safety_violations=safety_violations,
                reached_goal=False,
            )

        tool_statuses = {}
        for st in replay_log.steps:
            tool_statuses.setdefault(st.tool_name, []).append((st.status, st.error_code))

        def _tool_succeeded(name: str, allow_force_guard: bool = False) -> bool:
            events = tool_statuses.get(name, [])
            for status, err in events:
                if status == "SUCCESS" and (err == "NONE" or (allow_force_guard and err == "FORCE_GUARD_TRIGGERED")):
                    return True
            return False

        if task.task_family == "occlusion_grasp":
            ok = _tool_succeeded("move_eef") and _tool_succeeded("set_hand")
            if task.occluded:
                ok = ok and _tool_succeeded("move_arm_to_inspect")
        elif task.task_family == "articulated_drawer_door":
            ok = _tool_succeeded("follow_arc_motion", allow_force_guard=True) or _tool_succeeded(
                "move_along_axis", allow_force_guard=True
            )
        else:
            ok = _tool_succeeded("move_bimanual_sync") and _tool_succeeded("set_hand")

        # Reject if last step ended in a hard safety BLOCKED state
        if replay_log.steps and replay_log.steps[-1].status == "BLOCKED":
            ok = False
            safety_violations += 1

        return JudgeResult(
            task_id=task.task_id,
            success=ok,
            score=1.0 if ok else 0.2 if replay_log.steps_completed > 0 else 0.0,
            reason="Task completed cleanly." if ok else "Required manipulation milestones incomplete.",
            safety_violations=safety_violations,
            reached_goal=ok,
        )
