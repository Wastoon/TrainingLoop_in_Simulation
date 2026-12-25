"""S1 high-frequency skill policy registry with hot-reload support."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Protocol

from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES


class S1SkillPolicy(Protocol):
    """Protocol for learned S1 policies (ACT / Diffusion Policy) called by ``run_s1_skill``."""

    name: str
    version: str

    def reset(self, context: Mapping[str, Any]) -> None:
        ...

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        ...

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        ...


class MockReachS1Skill:
    """Deterministic lightweight S1 mock skill for Phase 1 pipeline verification."""

    def __init__(
        self,
        name: str = "mock_reach_ready",
        version: str = "0.1.0",
        goal_q: Optional[Mapping[str, float]] = None,
        steps_to_complete: int = 8,
    ) -> None:
        self.name = name
        self.version = version
        self.steps_to_complete = max(1, int(steps_to_complete))
        self._step: int = 0
        self._start_q: Dict[str, float] = {}
        self.goal_q: Dict[str, float] = dict(
            goal_q
            if goal_q is not None
            else {
                "right_shoulder_pitch_joint": -0.35,
                "right_elbow_joint": 0.55,
            }
        )

    def reset(self, context: Mapping[str, Any]) -> None:
        del context
        self._step = 0
        self._start_q = {}

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        q_cur = obs.get("upper_body_q", {})
        if not self._start_q:
            self._start_q = {
                n: float(q_cur.get(n, 0.0)) for n in UPPER_BODY_JOINT_NAMES
            }
        self._step += 1
        alpha = min(1.0, self._step / self.steps_to_complete)
        action: Dict[str, float] = {}
        for name, target in self.goal_q.items():
            start = self._start_q.get(name, 0.0)
            action[name] = start + alpha * (float(target) - start)
        return action

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        del obs
        return self._step >= self.steps_to_complete


class S1SkillRegistry:
    """Registry managing S1 policy checkpoints and zero-downtime hot reload."""

    def __init__(self) -> None:
        self._skills: Dict[str, S1SkillPolicy] = {}

    def register(self, skill: S1SkillPolicy) -> None:
        self._skills[skill.name] = skill

    def hot_reload(self, skill_name: str, new_skill: S1SkillPolicy) -> None:
        """Atomically replace or insert a validated S1 policy."""
        if new_skill.name != skill_name:
            raise ValueError(
                f"Skill name mismatch on hot_reload: expected {skill_name!r}, got {new_skill.name!r}."
            )
        self._skills[skill_name] = new_skill

    def get(self, skill_name: str) -> Optional[S1SkillPolicy]:
        return self._skills.get(skill_name)

    def list_skills(self) -> List[Dict[str, str]]:
        return [
            {"name": name, "version": getattr(skill, "version", "0.0.0")}
            for name, skill in sorted(self._skills.items())
        ]
