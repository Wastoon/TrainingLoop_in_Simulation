"""Autonomous Dual-Track Training Flywheel orchestrating 50+ unattended episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.perception_stub import SimScenePerceptionProvider
from roboticx_sim_harness.core.s1_registry import S1SkillRegistry
from roboticx_sim_harness.core.skill_library import SkillLibrary
from roboticx_sim_harness.mcp_server import G1MCPGateway
from roboticx_sim_harness.runtime import (
    HeadlessOrchestrator,
    InProcessMCPClient,
    ScriptedS2Backend,
    create_s2_backend,
)
from roboticx_sim_harness.training.curriculum import (
    AutomaticTaskJudge,
    CurriculumTask,
    OpenWorldCurriculumGenerator,
)
from roboticx_sim_harness.training.recorder import (
    LeRobotDatasetExporter,
    SidecarEpisodeRecorder,
)
from roboticx_sim_harness.training.s1_trainer import S1FlywheelTrainer, S1TrainingReport
from roboticx_sim_harness.training.s2_distiller import (
    S2SkillDistiller,
    build_task_tool_plan,
    make_plan_policy_fn,
)


class FlywheelConfig(BaseModel):
    num_episodes: int = 50
    recording_hz: float = 30.0
    min_episodes_to_trigger_s1: int = 15
    heldout_eval_episodes: int = 6
    heldout_min_success_rate: float = 0.60
    s1_skill_name: str = "g1_act_generalist"
    inject_failure_rate: float = 0.20
    s2_provider: str = "scripted"
    sim_backend: str = "mock"
    domain_randomization: bool = False
    seed: int = 42


class FlywheelRunSummary(BaseModel):
    episodes_run: int
    crashes: int
    successful_episodes: int
    failed_episodes: int
    clean_episodes_exported: int
    rejected_episodes: int
    total_frames_exported: int
    skills_distilled_count: int
    distilled_skill_ids: List[str] = Field(default_factory=list)
    s1_training_report: Optional[S1TrainingReport] = None
    dataset_dir: str


class DualTrackFlywheelManager:
    """Runs unattended curriculum -> clean recording -> S2 distillation -> S1 hot-reload."""

    def __init__(
        self,
        config: Optional[FlywheelConfig] = None,
        skill_library: Optional[SkillLibrary] = None,
        s1_registry: Optional[S1SkillRegistry] = None,
    ) -> None:
        self.config = config or FlywheelConfig()
        self.skill_library = skill_library if skill_library is not None else SkillLibrary()
        self.s1_registry = s1_registry if s1_registry is not None else S1SkillRegistry()
        self.curriculum = OpenWorldCurriculumGenerator(seed=self.config.seed)
        self.judge = AutomaticTaskJudge()
        self.distiller = S2SkillDistiller(self.skill_library)
        self.trainer = S1FlywheelTrainer(
            skill_name=self.config.s1_skill_name,
            heldout_min_success_rate=self.config.heldout_min_success_rate,
        )
        self._sim_env: Any = None

    def _get_sim_env(self) -> Any:
        if self.config.sim_backend not in ("genesis", "mujoco"):
            return None
        if self._sim_env is None:
            if self.config.sim_backend == "genesis":
                from roboticx_sim_harness.backends.genesis_sim_env import (
                    GenesisInteractiveSimEnv,
                )

                self._sim_env = GenesisInteractiveSimEnv(
                    prefer_genesis=True,
                    domain_randomization=self.config.domain_randomization,
                )
            else:
                from roboticx_sim_harness.backends.mujoco_sim_env import (
                    MuJoCoInteractiveSimEnv,
                )

                self._sim_env = MuJoCoInteractiveSimEnv(prefer_mujoco=True)
        return self._sim_env

    def _run_single_episode(
        self,
        episode_idx: int,
        task: CurriculumTask,
        exporter: Optional[LeRobotDatasetExporter],
        recorder: Optional[SidecarEpisodeRecorder],
    ) -> Dict[str, Any]:
        bridge = UnitreeDDSBridge(mode="mock")
        sim_env = self._get_sim_env()
        if sim_env is not None:
            sim_env.reset()
        perception = SimScenePerceptionProvider(
            objects=self.curriculum.build_perception_objects(task)
        )
        harness = G1HarnessAPI(
            dds_bridge=bridge,
            perception_provider=perception,
            s1_registry=self.s1_registry,
            max_history_image_steps=3,
        )

        def _image_hook(tool: str, args: Dict[str, Any]) -> Dict[str, str]:
            del tool, args
            if sim_env is not None:
                q_upper = bridge.get_lowstate()["upper_body_q"]
                frame = sim_env.capture_frame("head_rgbd", q_upper)
                return {"head_rgbd": f"frame:{frame.rgb.shape[1]}x{frame.rgb.shape[0]}"}
            return {"head_rgbd": "I" * 2048}

        gateway = G1MCPGateway(
            harness=harness,
            skill_library=self.skill_library,
            max_history_image_steps=3,
            image_hook=_image_hook,
        )
        client = InProcessMCPClient(gateway)

        if self.config.s2_provider == "scripted":
            plan = build_task_tool_plan(task, self.skill_library)
            s2_backend = ScriptedS2Backend(make_plan_policy_fn(plan))
        else:
            s2_backend = create_s2_backend(provider=self.config.s2_provider)
        orch = HeadlessOrchestrator(
            mcp_client=client, s2_backend=s2_backend, max_history_image_steps=3
        )

        if recorder is not None:
            recorder.start_episode(f"ep_{episode_idx:04d}", task)

        def _on_step(step_rec: Any) -> None:
            cur_q = bridge.get_lowstate()["upper_body_q"]
            if sim_env is not None:
                sim_env.step_physics(cur_q, steps=4)
            if recorder is not None:
                recorder.capture_step(bridge, action_q_dict=cur_q, repeat_ticks=3)

        replay = orch.run_episode(
            task_prompt=task.instruction,
            max_steps=12,
            max_context_tokens=64000,
            on_step=_on_step,
        )
        judge_res = self.judge.evaluate(task, harness, replay)
        exported_path = None
        if exporter is not None and recorder is not None:
            exported_path = exporter.export_clean_episode(recorder, task, judge_res)

        distill_report = self.distiller.distill_episode(task, replay, judge_res)
        return {
            "replay": replay,
            "judge": judge_res,
            "exported": exported_path is not None,
            "distilled_ids": distill_report.distilled_skill_ids,
        }

    def run_flywheel(
        self,
        dataset_dir: Union[str, Path],
        checkpoint_dir: Union[str, Path],
    ) -> FlywheelRunSummary:
        tasks = self.curriculum.generate_batch(
            num_tasks=self.config.num_episodes,
            split="train",
            inject_failure_rate=self.config.inject_failure_rate,
        )
        exporter = LeRobotDatasetExporter(
            output_dir=dataset_dir, fps=self.config.recording_hz
        )
        recorder = SidecarEpisodeRecorder(recording_hz=self.config.recording_hz)

        crashes = 0
        successes = 0
        failures = 0
        exported = 0
        rejected = 0
        distilled_ids: List[str] = []

        for idx, task in enumerate(tasks):
            try:
                res = self._run_single_episode(idx, task, exporter, recorder)
                if res["judge"].success:
                    successes += 1
                else:
                    failures += 1
                if res["exported"]:
                    exported += 1
                else:
                    rejected += 1
                for sid in res["distilled_ids"]:
                    if sid not in distilled_ids:
                        distilled_ids.append(sid)
            except Exception:
                crashes += 1
                failures += 1
                rejected += 1

        s1_report: Optional[S1TrainingReport] = None
        if exported >= self.config.min_episodes_to_trigger_s1:
            eval_harness = G1HarnessAPI(
                dds_bridge=UnitreeDDSBridge(mode="mock"),
                s1_registry=self.s1_registry,
            )
            s1_report = self.trainer.train_and_maybe_hot_reload(
                dataset_dir=dataset_dir,
                checkpoint_dir=checkpoint_dir,
                s1_registry=self.s1_registry,
                eval_harness=eval_harness,
                version="1.0.0",
                heldout_eval_episodes=self.config.heldout_eval_episodes,
            )

        return FlywheelRunSummary(
            episodes_run=len(tasks),
            crashes=crashes,
            successful_episodes=successes,
            failed_episodes=failures,
            clean_episodes_exported=exported,
            rejected_episodes=rejected,
            total_frames_exported=exporter.total_frames,
            skills_distilled_count=len(distilled_ids),
            distilled_skill_ids=distilled_ids,
            s1_training_report=s1_report,
            dataset_dir=str(dataset_dir),
        )

    def evaluate_ab_skill_injection(
        self,
        num_tasks: int = 9,
        distilled_library: Optional[SkillLibrary] = None,
    ) -> Dict[str, Any]:
        """Compare zero-shot (empty library) vs distilled SkillLibrary on held-out tasks."""
        heldout_tasks = self.curriculum.generate_batch(
            num_tasks=num_tasks, split="heldout", inject_failure_rate=0.0
        )
        treated_lib = distilled_library if distilled_library is not None else self.skill_library
        empty_lib = SkillLibrary()

        def _run_batch(lib: SkillLibrary) -> tuple:
            total_steps = 0
            total_tokens = 0
            ok_count = 0
            saved = self.skill_library
            self.skill_library = lib
            try:
                for idx, task in enumerate(heldout_tasks):
                    res = self._run_single_episode(idx, task, exporter=None, recorder=None)
                    replay = res["replay"]
                    total_steps += replay.steps_completed
                    total_tokens += replay.final_context_tokens
                    if res["judge"].success:
                        ok_count += 1
            finally:
                self.skill_library = saved
            return total_steps, total_tokens, ok_count

        base_steps, base_tokens, base_ok = _run_batch(empty_lib)
        skill_steps, skill_tokens, skill_ok = _run_batch(treated_lib)
        step_red_pct = ((base_steps - skill_steps) / max(base_steps, 1)) * 100.0
        token_red_pct = ((base_tokens - skill_tokens) / max(base_tokens, 1)) * 100.0
        return {
            "heldout_tasks": num_tasks,
            "baseline_steps": base_steps,
            "with_skills_steps": skill_steps,
            "step_reduction_pct": round(step_red_pct, 2),
            "baseline_tokens": base_tokens,
            "with_skills_tokens": skill_tokens,
            "token_reduction_pct": round(token_red_pct, 2),
            "baseline_successes": base_ok,
            "with_skills_successes": skill_ok,
            "passed": step_red_pct >= 30.0 and token_red_pct >= 30.0,
        }
