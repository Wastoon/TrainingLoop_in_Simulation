"""Structured S2 symbolic skill library (failure -> diagnosis -> fix)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from pydantic import BaseModel, Field


class SymbolicSkill(BaseModel):
    """Reusable symbolic repair/strategy skill injected into ``g1://skills/active``."""

    skill_id: str
    title: str
    task_tags: List[str] = Field(default_factory=list)
    trigger_error_codes: List[str] = Field(default_factory=list)
    failure_pattern: str
    diagnosis: str
    fix_strategy: str
    example_tool_sequence: List[str] = Field(default_factory=list)
    success_count: int = 1
    version: str = "1.0.0"


class SkillLibrary:
    """In-memory and JSON-persisted store of S2 symbolic skills."""

    def __init__(self, skills: Optional[Sequence[SymbolicSkill]] = None) -> None:
        self._skills: Dict[str, SymbolicSkill] = {}
        for sk in skills or ():
            self.add_or_update(sk)

    @classmethod
    def with_default_skills(cls) -> "SkillLibrary":
        return cls(
            skills=[
                SymbolicSkill(
                    skill_id="occlusion_active_inspect",
                    title="Active wrist inspection under >50% occlusion",
                    task_tags=["perception", "occlusion", "grasp", "active_vision"],
                    trigger_error_codes=["VISUAL_OCCLUSION_AND_TILT_RISK"],
                    failure_pattern="head_rgbd reports occlusion_ratio > 0.50 or pose_uncertainty_m > 0.03 m",
                    diagnosis="Foreground object obscures target in fixed head camera view, skewing 3D centroid.",
                    fix_strategy=(
                        "Move the recommended idle arm's wrist camera laterally around the occluder "
                        "using move_arm_to_inspect, then re-run locate_object_3d with both wrist and head cameras."
                    ),
                    example_tool_sequence=[
                        "locate_object_3d",
                        "move_arm_to_inspect",
                        "locate_object_3d",
                    ],
                    success_count=3,
                ),
                SymbolicSkill(
                    skill_id="workspace_navigate_closer",
                    title="Navigate closer when target exceeds 0.45 m arm reach",
                    task_tags=["reach", "navigation", "manipulation", "grasp"],
                    trigger_error_codes=["WORKSPACE_OR_COM_LIMIT"],
                    failure_pattern="move_eef blocked because target exceeds G1 0.45 m arm reach or CoM limit",
                    diagnosis="Pelvis base stands too far from object for safe upper-body IK.",
                    fix_strategy=(
                        "Call navigate_to_object (or walk_relative) delegated to S0 WBC to reduce "
                        "base-to-target distance, then retry move_eef."
                    ),
                    example_tool_sequence=[
                        "move_eef",
                        "navigate_to_object",
                        "move_eef",
                    ],
                    success_count=3,
                ),
                SymbolicSkill(
                    skill_id="compliant_articulated_interaction",
                    title="Force-guarded & compliant control for drawers/doors",
                    task_tags=["drawer", "cabinet", "door", "articulated", "contact"],
                    trigger_error_codes=["FORCE_GUARD_TRIGGERED", "TORQUE_LIMIT_EXCEEDED"],
                    failure_pattern="Rigid position command overloads wrist torque or hits contact wall on hinged furniture",
                    diagnosis="Articulated joints constrain motion to 1-DOF linear/arc manifolds.",
                    fix_strategy=(
                        "For drawers/buttons use move_along_axis with stop_on_force_n; "
                        "for hinged doors use follow_arc_motion with compliance_stiffness <= 0.6."
                    ),
                    example_tool_sequence=[
                        "detect_affordance",
                        "move_along_axis",
                        "follow_arc_motion",
                    ],
                    success_count=3,
                ),
            ]
        )

    def add_or_update(self, skill: SymbolicSkill) -> None:
        self._skills[skill.skill_id] = skill

    def get(self, skill_id: str) -> Optional[SymbolicSkill]:
        return self._skills.get(skill_id)

    def list_all(self) -> List[SymbolicSkill]:
        return list(self._skills.values())

    def retrieve(
        self,
        task_query: Optional[str] = None,
        error_code: Optional[str] = None,
        top_k: int = 5,
    ) -> List[SymbolicSkill]:
        scored: List[tuple] = []
        q_tokens = set((task_query or "").lower().split())
        err = (error_code or "").strip().upper()

        for skill in self._skills.values():
            score = 0.0
            if err and err in [c.upper() for c in skill.trigger_error_codes]:
                score += 10.0
            if q_tokens:
                haystack = (
                    f"{skill.title} {' '.join(skill.task_tags)} "
                    f"{skill.failure_pattern} {skill.fix_strategy}"
                ).lower()
                score += sum(1.0 for tok in q_tokens if tok in haystack)
            if not q_tokens and not err:
                score = float(skill.success_count)
            scored.append((score, skill.success_count, skill))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[: max(1, top_k)]]

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "count": len(self._skills),
            "skills": [sk.model_dump(mode="json") for sk in self._skills.values()],
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "SkillLibrary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        skills = [SymbolicSkill(**item) for item in data.get("skills", [])]
        return cls(skills=skills)
