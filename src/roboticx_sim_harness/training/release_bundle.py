"""Phase 5 end-to-end held-out flywheel integration & deliverable bundle generator."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.backends.factory import run_real_g1_preflight
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.perception_stub import SimScenePerceptionProvider
from roboticx_sim_harness.core.skill_library import SkillLibrary
from roboticx_sim_harness.mcp_server import G1MCPGateway
from roboticx_sim_harness.runtime import (
    HeadlessOrchestrator,
    InProcessMCPClient,
    ScriptedS2Backend,
)
from roboticx_sim_harness.training.curriculum import TASK_FAMILIES
from roboticx_sim_harness.training.flywheel import (
    DualTrackFlywheelManager,
    FlywheelConfig,
)
from roboticx_sim_harness.training.s2_distiller import (
    build_task_tool_plan,
    make_plan_policy_fn,
)


class HeldoutEvalMetrics(BaseModel):
    num_tasks: int
    per_family_success_rate: Dict[str, float]
    overall_success_rate: float
    mean_duration_s: float
    mean_wall_clock_s: float = 0.0
    mean_steps: float
    mean_tokens: float


class Phase5FlywheelComparison(BaseModel):
    baseline: HeldoutEvalMetrics
    post_flywheel: HeldoutEvalMetrics
    success_rate_gain: float
    duration_reduction_pct: float
    step_reduction_pct: float
    s1_hot_reloaded: bool
    passed: bool


class ReleaseBundleManifest(BaseModel):
    output_dir: str
    dataset_dir: str
    skill_library_path: str
    s1_checkpoint_dir: str
    real_g1_config_path: str
    preflight_report_path: str
    eval_report_path: str
    files_present: bool


def evaluate_heldout_suite(
    manager: DualTrackFlywheelManager,
    num_tasks: int = 15,
    eval_max_steps: int = 5,
    skill_library: Optional[SkillLibrary] = None,
) -> HeldoutEvalMetrics:
    """Evaluate zero-shot or post-flywheel policy on disjoint held-out tasks under step budget."""
    heldout_tasks = manager.curriculum.generate_batch(
        num_tasks=num_tasks, split="heldout", inject_failure_rate=0.0
    )
    active_lib = skill_library if skill_library is not None else manager.skill_library

    per_fam_ok: Dict[str, int] = {fam: 0 for fam in TASK_FAMILIES}
    per_fam_total: Dict[str, int] = {fam: 0 for fam in TASK_FAMILIES}
    sim_durations: List[float] = []
    wall_durations: List[float] = []
    steps_list: List[int] = []
    tokens_list: List[int] = []
    total_ok = 0
    s2_turn_latency_s = 1.2  # Representative S2 inference latency per decision turn

    for task in heldout_tasks:
        t0 = time.perf_counter()
        bridge = UnitreeDDSBridge(mode="mock")
        perception = SimScenePerceptionProvider(
            objects=manager.curriculum.build_perception_objects(task)
        )
        harness = G1HarnessAPI(
            dds_bridge=bridge,
            perception_provider=perception,
            s1_registry=manager.s1_registry,
            max_history_image_steps=3,
        )
        gateway = G1MCPGateway(
            harness=harness,
            skill_library=active_lib,
            max_history_image_steps=3,
            image_hook=lambda tool, args: {"head_rgbd": "H" * 2048},
        )
        client = InProcessMCPClient(gateway)
        plan = build_task_tool_plan(task, active_lib)
        orch = HeadlessOrchestrator(
            mcp_client=client,
            s2_backend=ScriptedS2Backend(make_plan_policy_fn(plan)),
            max_history_image_steps=3,
        )
        replay = orch.run_episode(
            task_prompt=task.instruction,
            max_steps=eval_max_steps,
            max_context_tokens=64000,
        )
        elapsed_wall_s = time.perf_counter() - t0
        # Estimated real robot + S2 episode time: commanded primitive durations + per-turn S2 latency
        prim_dur_s = sum(float(st.arguments.get("duration_s", 0.25)) for st in replay.steps)
        est_sim_s = prim_dur_s + replay.steps_completed * s2_turn_latency_s
        judge = manager.judge.evaluate(task, harness, replay)

        per_fam_total[task.task_family] += 1
        if judge.success:
            total_ok += 1
            per_fam_ok[task.task_family] += 1
        sim_durations.append(est_sim_s)
        wall_durations.append(elapsed_wall_s)
        steps_list.append(replay.steps_completed)
        tokens_list.append(replay.final_context_tokens)

    per_fam_sr = {
        fam: round(per_fam_ok[fam] / max(per_fam_total[fam], 1), 4)
        for fam in TASK_FAMILIES
    }
    return HeldoutEvalMetrics(
        num_tasks=num_tasks,
        per_family_success_rate=per_fam_sr,
        overall_success_rate=round(total_ok / max(num_tasks, 1), 4),
        mean_duration_s=round(sum(sim_durations) / max(len(sim_durations), 1), 4),
        mean_wall_clock_s=round(sum(wall_durations) / max(len(wall_durations), 1), 5),
        mean_steps=round(sum(steps_list) / max(len(steps_list), 1), 3),
        mean_tokens=round(sum(tokens_list) / max(len(tokens_list), 1), 1),
    )


def run_phase5_end_to_end_bundle(
    output_dir: Union[str, Path],
    num_train_episodes: int = 36,
    num_heldout_tasks: int = 15,
    eval_max_steps: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run baseline -> 1 flywheel round -> post-flywheel held-out eval -> real_g1 preflight & bundle."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_dir = out / "dataset"
    skills_path = out / "skills" / "skill_library.json"
    s1_ckpt_dir = out / "checkpoints" / "s1" / "g1_act_generalist"
    real_cfg_dst = out / "configs" / "real_g1.yaml"
    preflight_path = out / "real_g1_preflight.json"
    eval_report_path = out / "flywheel_eval_report.json"

    cfg = FlywheelConfig(
        num_episodes=num_train_episodes,
        recording_hz=30.0,
        min_episodes_to_trigger_s1=12,
        heldout_eval_episodes=6,
        heldout_min_success_rate=0.60,
        s1_skill_name="g1_act_generalist",
        inject_failure_rate=0.20,
        seed=seed,
    )
    manager = DualTrackFlywheelManager(config=cfg)

    # 1. Zero-shot baseline on held-out suite (empty skill library)
    baseline = evaluate_heldout_suite(
        manager,
        num_tasks=num_heldout_tasks,
        eval_max_steps=eval_max_steps,
        skill_library=SkillLibrary(),
    )

    # 2. One full dual-track flywheel round
    fw_summary = manager.run_flywheel(
        dataset_dir=dataset_dir, checkpoint_dir=s1_ckpt_dir
    )
    manager.skill_library.save_json(skills_path)

    # 3. Post-flywheel evaluation on exact same held-out tasks
    post = evaluate_heldout_suite(
        manager,
        num_tasks=num_heldout_tasks,
        eval_max_steps=eval_max_steps,
        skill_library=manager.skill_library,
    )

    sr_gain = post.overall_success_rate - baseline.overall_success_rate
    dur_red_pct = (
        (baseline.mean_duration_s - post.mean_duration_s)
        / max(baseline.mean_duration_s, 1e-6)
    ) * 100.0
    step_red_pct = (
        (baseline.mean_steps - post.mean_steps) / max(baseline.mean_steps, 1e-6)
    ) * 100.0
    s1_reloaded = bool(
        fw_summary.s1_training_report is not None
        and fw_summary.s1_training_report.hot_reloaded
    )
    comparison = Phase5FlywheelComparison(
        baseline=baseline,
        post_flywheel=post,
        success_rate_gain=round(sr_gain, 4),
        duration_reduction_pct=round(dur_red_pct, 2),
        step_reduction_pct=round(step_red_pct, 2),
        s1_hot_reloaded=s1_reloaded,
        passed=(
            sr_gain >= 0.20
            and post.mean_duration_s < baseline.mean_duration_s
            and s1_reloaded
        ),
    )

    # 4. Real G1 config switch artifact & preflight validation
    real_cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(get_repo_root() / "configs/backends/real_g1.yaml", real_cfg_dst)
    preflight = run_real_g1_preflight()
    preflight_path.write_text(
        json.dumps(preflight.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    eval_report_path.write_text(
        json.dumps(comparison.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    required = (
        dataset_dir / "meta" / "info.json",
        skills_path,
        s1_ckpt_dir / "meta.json",
        real_cfg_dst,
        preflight_path,
        eval_report_path,
    )
    files_present = all(p.exists() for p in required)
    manifest = ReleaseBundleManifest(
        output_dir=str(out),
        dataset_dir=str(dataset_dir),
        skill_library_path=str(skills_path),
        s1_checkpoint_dir=str(s1_ckpt_dir),
        real_g1_config_path=str(real_cfg_dst),
        preflight_report_path=str(preflight_path),
        eval_report_path=str(eval_report_path),
        files_present=files_present,
    )
    overall = comparison.passed and preflight.passed and files_present
    return {
        "flywheel_comparison": comparison.model_dump(mode="json"),
        "real_g1_preflight": preflight.model_dump(mode="json"),
        "deliverable_bundle": manifest.model_dump(mode="json"),
        "train_clean_episodes_exported": fw_summary.clean_episodes_exported,
        "skills_distilled_count": fw_summary.skills_distilled_count,
        "overall_passed": overall,
    }
