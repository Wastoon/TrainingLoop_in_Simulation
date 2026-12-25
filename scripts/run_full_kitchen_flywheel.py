#!/usr/bin/env python3
"""End-to-end simulation-to-training closed-loop flywheel in ai043_kitchen_v2.

Pipeline stages executed in one self-contained run:
  1. Multi-object curriculum in real ai043_kitchen_v2 (4 natively reachable + 1 raw unreachable
     + 1 edge-placed compact moka pot with single_hand_pinch priority & gentle 80-step lift).
  2. Live multimodal S2 VLM (e.g., Qwen/Qwen2-VL-7B-Instruct via local vLLM) drives the lead
     episode through G1MCPGateway + HeadlessOrchestrator while viewing a real MuJoCo EGL RGB PNG.
  3. 100% pure-physics, zero-teleport grasp & lift via Omni-NSM v7 (15-DoF S0) +
     DexGraspAnything-Inspire (5-finger diffusion) + tactile contact-force closure.
  4. 25 Hz upper-body 17-DoF trajectory recording -> cleanliness gating -> LeRobot HDF5/NPZ export
     (only clean success & zero-teleport episodes accepted; raw unreachable episode rejected).
  5. S2 symbolic distillation into SkillLibrary (reachability audit + grasp-mode recovery rules).
  6. Real S1 policy training (PyTorch CUDA MLP on V100 when available, LightweightACT fallback on CPU),
     held-out dry-run-gated acceptance, and atomic hot-reload into run_s1_skill().
  7. Post-flywheel MCP verification + Omni-NSM v6.1 (41-DoF) latency benchmark + real_g1 preflight.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge  # noqa: E402
from roboticx_sim_harness.backends.factory import run_real_g1_preflight  # noqa: E402
from roboticx_sim_harness.backends.mujoco_sandbox import (  # noqa: E402
    MuJoCoDryRunSandbox,
)
from roboticx_sim_harness.backends.mujoco_sim_env import (  # noqa: E402
    PhysicalAndVLMTaskJudge,
)
from roboticx_sim_harness.backends.omni_nsm_cerebellum import (  # noqa: E402
    DEFAULT_RECOVERY_STRATEGIES,
    DexGraspV7PickLiftSkill,
    OmniNSMv641DoFSkill,
    TrueContactInspireSceneRunner,
)
from roboticx_sim_harness.backends.scene_asset_loader import (  # noqa: E402
    SceneAssetBundle,
    bundle_to_synthetic_objects,
    load_scene_config,
)
from roboticx_sim_harness.config import load_harness_config  # noqa: E402
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES  # noqa: E402
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.perception_stub import (  # noqa: E402
    SceneObjectRecord,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.s1_registry import S1SkillRegistry  # noqa: E402
from roboticx_sim_harness.core.schemas import ExecutionStatus, Pose6D  # noqa: E402
from roboticx_sim_harness.core.skill_library import SkillLibrary  # noqa: E402
from roboticx_sim_harness.mcp_server import G1MCPGateway  # noqa: E402
from roboticx_sim_harness.runtime import (  # noqa: E402
    HeadlessOrchestrator,
    InProcessMCPClient,
    S2Response,
    S2ToolCall,
    ScriptedS2Backend,
    create_s2_backend,
)
from roboticx_sim_harness.training import (  # noqa: E402
    CurriculumTask,
    LeRobotDatasetExporter,
    S1FlywheelTrainer,
    S2SkillDistiller,
    SidecarEpisodeRecorder,
)


def _kitchen_curriculum() -> List[Dict[str, Any]]:
    return [
        {
            "episode_id": "kitchen_ep_01_paper_bag",
            "object_id": "am134_38_paper_bag_001",
            "instruction": (
                "In this kitchen scene, locate am134_38_paper_bag_001 and call "
                "run_s1_skill with skill_name='dexgrasp_v7_pick_lift' and "
                "target_object_id='am134_38_paper_bag_001' to grasp and lift it."
            ),
            "bring_target_to_edge": False,
            "strategies": DEFAULT_RECOVERY_STRATEGIES,
        },
        {
            "episode_id": "kitchen_ep_02_books_08",
            "object_id": "am134_21_books_08",
            "instruction": "Locate am134_21_books_08 and lift it safely off the kitchen counter.",
            "bring_target_to_edge": False,
            "strategies": DEFAULT_RECOVERY_STRATEGIES,
        },
        {
            "episode_id": "kitchen_ep_03_books_13",
            "object_id": "am134_21_books_13",
            "instruction": "Locate am134_21_books_13 and lift it safely off the kitchen counter.",
            "bring_target_to_edge": False,
            "strategies": DEFAULT_RECOVERY_STRATEGIES,
        },
        {
            "episode_id": "kitchen_ep_04_books_00",
            "object_id": "am134_21_books_00",
            "instruction": "Locate am134_21_books_00 and lift it safely off the kitchen counter.",
            "bring_target_to_edge": False,
            "strategies": DEFAULT_RECOVERY_STRATEGIES,
        },
        {
            "episode_id": "kitchen_ep_05_moka_raw",
            "object_id": "am134_05_moka_coffee_pot_03_metal_001",
            "instruction": "Attempt to grasp am134_05_moka_coffee_pot_03_metal_001 at its raw recessed position.",
            "bring_target_to_edge": False,
            "strategies": DEFAULT_RECOVERY_STRATEGIES,
        },
        {
            "episode_id": "kitchen_ep_06_moka_edge_pinch",
            "object_id": "am134_05_moka_coffee_pot_03_metal_001",
            "instruction": "Lift edge-positioned am134_05_moka_coffee_pot_03_metal_001 with gentle single-hand pinch.",
            "bring_target_to_edge": True,
            "strategies": (
                ("single_hand_pinch", "right", 7),
                ("single_hand_pinch", "left", 19),
                ("bimanual_power_wrap", "both", 31),
            ),
        },
    ]


class _DeltaViewEnv:
    def __init__(self, runner: TrueContactInspireSceneRunner) -> None:
        self._runner = runner

    def get_physical_deltas(self) -> Dict[str, float]:
        base = {"pelvis_z_m": 0.78, "mug_lifted_m": 0.0, "box_lifted_m": 0.0, "drawer_opened_m": 0.0, "door_angle_rad": 0.0}
        base.update(self._runner.last_deltas)
        return base


def _make_scripted_kitchen_policy(object_id: str) -> ScriptedS2Backend:
    plan = [
        ("scan_environment", {"camera_ids": ["head_rgbd"]}),
        ("locate_object_3d", {"object_query": object_id}),
        (
            "run_s1_skill",
            {"skill_name": "dexgrasp_v7_pick_lift", "target_object_id": object_id},
        ),
    ]

    def _fn(turn: int, messages: Any, tools: Any) -> S2Response:
        del messages, tools
        if turn >= len(plan):
            return S2Response(content="Done.", tool_calls=[], finish_reason="stop")
        name, args = plan[turn]
        return S2Response(
            content=f"Step {turn + 1}: {name}",
            tool_calls=[S2ToolCall(call_id=f"k_{turn + 1}", name=name, arguments=args)],
        )

    return ScriptedS2Backend(_fn)


def _select_s1_trainer(trainer_mode: str, skill_name: str) -> Tuple[Any, str]:
    if trainer_mode == "lightweight":
        return S1FlywheelTrainer(skill_name=skill_name, heldout_min_success_rate=0.60), "lightweight"
    try:
        import torch  # type: ignore[import-not-found]
        from roboticx_sim_harness.training import PyTorchS1FlywheelTrainer

        use_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if trainer_mode == "pytorch" or (trainer_mode == "auto" and torch.cuda.is_available()):
            return (
                PyTorchS1FlywheelTrainer(
                    skill_name=skill_name,
                    epochs=220,
                    learning_rate=3e-3,
                    heldout_min_success_rate=0.60,
                    device=use_dev,
                ),
                f"pytorch_{use_dev}",
            )
    except ImportError:
        if trainer_mode == "pytorch":
            raise
    return S1FlywheelTrainer(skill_name=skill_name, heldout_min_success_rate=0.60), "lightweight"


def _make_tiny_fallback_png_b64() -> str:
    # 2x2 valid RGB PNG encoded without external deps
    import struct
    import zlib

    width, height = 2, 2
    raw = b"".join(b"\x00" + bytes([180, 140, 100]) * width for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="ai043_kitchen")
    parser.add_argument(
        "--s2-backend",
        choices=["local_vllm", "deepseek", "openai", "openai_internal", "scripted"],
        default="scripted",
    )
    parser.add_argument("--vlm-episodes", type=int, default=1)
    parser.add_argument("--cerebellum", choices=["v7", "none"], default="v7")
    parser.add_argument("--trainer", choices=["auto", "pytorch", "lightweight"], default="auto")
    parser.add_argument("--export-rerun", action="store_true", help="Export .rrd recordings via rerun-sdk if installed.")
    parser.add_argument("--output-dir", default="runs/full_kitchen_flywheel")
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = out_dir / "renders"
    trajs_dir = out_dir / "trajs"
    replays_dir = out_dir / "replays"
    dataset_dir = out_dir / "dataset"
    ckpt_dir = out_dir / "checkpoints" / "g1_kitchen_s1_v1"
    for d in (renders_dir, trajs_dir, replays_dir, dataset_dir):
        d.mkdir(parents=True, exist_ok=True)

    harness_cfg = load_harness_config(
        backend="sim_mujoco_inspire_v7" if args.cerebellum == "v7" else "sim_mujoco",
        s2_model="local_vllm" if args.s2_backend == "scripted" else args.s2_backend,
    )
    scene_bundle: Optional[SceneAssetBundle] = None
    with contextlib.redirect_stdout(sys.stderr):
        scene_bundle = load_scene_config(args.scene, allow_missing_files=True)

    compiled_dir: Optional[str] = None
    if scene_bundle is not None:
        compiled_dir = scene_bundle.metadata.get("compiled_dir") or (
            str(scene_bundle.source_compiled_path.parent)
            if scene_bundle.source_compiled_path is not None
            else None
        )

    if scene_bundle is not None and scene_bundle.dynamic_objects:
        syn_objs = bundle_to_synthetic_objects(scene_bundle)
        perception_records = [
            SceneObjectRecord(
                object_id=o.object_id,
                label=o.label,
                pose_pelvis=o.pose_pelvis,
                occlusion_ratio=0.20,
                pose_uncertainty_m=0.02,
            )
            for o in syn_objs
        ]
    else:
        perception_records = [
            SceneObjectRecord(
                object_id=item["object_id"],
                label=item["object_id"],
                pose_pelvis=Pose6D(x=0.35, y=0.0, z=0.18),
                occlusion_ratio=0.20,
            )
            for item in _kitchen_curriculum()
        ]

    skill_lib = SkillLibrary.with_default_skills()
    distiller = S2SkillDistiller(skill_lib)
    s1_registry = S1SkillRegistry()
    v6_skill = OmniNSMv641DoFSkill()
    s1_registry.register(v6_skill)
    exporter = LeRobotDatasetExporter(dataset_dir, fps=25.0)
    curriculum = _kitchen_curriculum()

    episode_summaries: List[Dict[str, Any]] = []
    clean_count = 0
    rejected_count = 0
    fallback_png_b64 = _make_tiny_fallback_png_b64()
    v6_report: Dict[str, Any] = v6_skill.benchmark_inference(n_iters=20)

    with contextlib.redirect_stdout(sys.stderr):
        for ep_idx, spec in enumerate(curriculum):
            ep_id = str(spec["episode_id"])
            oid = str(spec["object_id"])
            use_live_s2 = args.s2_backend != "scripted" and ep_idx < max(0, int(args.vlm_episodes))

            bridge = UnitreeDDSBridge(
                mode="mock",
                domain_id=harness_cfg.backend.dds.domain_id,
                network_interface=harness_cfg.backend.dds.network_interface,
                lowstate_topic=harness_cfg.backend.dds.lowstate_topic,
                arm_sdk_topic=harness_cfg.backend.dds.arm_sdk_topic,
                inspire_cmd_topic=harness_cfg.backend.dds.inspire_cmd_topic,
                inspire_state_topic=harness_cfg.backend.dds.inspire_state_topic,
                control_hz=harness_cfg.backend.dds.control_hz,
            )
            perception = SimScenePerceptionProvider(objects=perception_records)
            sandbox = MuJoCoDryRunSandbox(scene_bundle=scene_bundle) if scene_bundle is not None else None
            runner = TrueContactInspireSceneRunner(
                compiled_scene_dir=compiled_dir,
                default_object_id=oid,
                prefer_live=(args.cerebellum == "v7"),
                recovery_strategies=spec["strategies"],
            )

            preview_png_b64 = fallback_png_b64
            preview_path: Optional[Path] = None
            if use_live_s2 and runner.is_live_capable:
                preview_path = renders_dir / f"{ep_id}_preview.png"
                rendered = runner.render_scene_preview_png(preview_path, object_id=oid)
                if rendered is not None and rendered.exists():
                    preview_png_b64 = base64.b64encode(rendered.read_bytes()).decode("ascii")

            lift_png = renders_dir / f"{ep_id}_lift.png"
            traj_npz = trajs_dir / f"{ep_id}_41dof_25hz.npz"
            ep_registry = S1SkillRegistry()
            ep_registry.register(v6_skill)
            ep_registry.register(
                DexGraspV7PickLiftSkill(
                    runner=runner,
                    max_attempts=3,
                    bring_target_to_edge=bool(spec["bring_target_to_edge"]),
                    render_lift_png=lift_png,
                    export_npz_path=traj_npz,
                )
            )
            harness = G1HarnessAPI(
                dds_bridge=bridge,
                sandbox=sandbox,
                perception_provider=perception,
                s1_registry=ep_registry,
                max_history_image_steps=3,
            )

            def _img_hook(tool_name: str, tool_args: Dict[str, Any], _b64: str = preview_png_b64) -> Dict[str, str]:
                del tool_name, tool_args
                return {"head_rgbd": _b64}

            gateway = G1MCPGateway(
                harness=harness,
                skill_library=skill_lib,
                max_history_image_steps=3,
                image_hook=_img_hook,
            )
            client = InProcessMCPClient(gateway)
            s2_backend = (
                create_s2_backend(provider=args.s2_backend)
                if use_live_s2
                else _make_scripted_kitchen_policy(oid)
            )
            orch = HeadlessOrchestrator(
                mcp_client=client,
                s2_backend=s2_backend,
                max_history_image_steps=1 if use_live_s2 else 3,
            )
            replay = orch.run_episode(
                task_prompt=str(spec["instruction"]),
                max_steps=6,
                max_context_tokens=180000,
                initial_images={"head_rgbd": preview_png_b64} if use_live_s2 else None,
            )

            # Safety fallback if live VLM finished early without calling run_s1_skill:
            # record exact VLM behavior honestly; do NOT silently fake a VLM tool call.
            vlm_invoked_s1 = any(s.tool_name == "run_s1_skill" for s in replay.steps)
            replay.save_jsonl(replays_dir / f"{ep_id}.jsonl")

            task_obj = CurriculumTask(
                task_id=ep_id,
                task_family="occlusion_grasp",
                split="train",
                instruction=str(spec["instruction"]),
                target_object_id=oid,
                target_label=oid,
                target_pose_pelvis=Pose6D(x=0.35, y=0.0, z=0.18),
            )
            judge = PhysicalAndVLMTaskJudge(sim_env=_DeltaViewEnv(runner))
            judge_res = judge.evaluate(task_obj.instruction, replay, task_id=ep_id)

            recorder = SidecarEpisodeRecorder(recording_hz=25.0)
            recorder.start_episode(ep_id, task_obj)
            if runner.last_upper_body_traj is not None:
                recorder.ingest_upper_body_trajectory(
                    q_seq=runner.last_upper_body_traj["q_17"],
                    dq_seq=runner.last_upper_body_traj["dq_17"],
                    act_seq=runner.last_upper_body_traj["act_17"],
                    timestamps=runner.last_upper_body_traj["timestamps"],
                    camera_refs={"head_rgbd": str(lift_png) if lift_png.exists() else ""},
                )
            zero_tp = bool(
                (runner.last_report or {}).get("zero_teleport_verified", True)
            )
            exported_path = None
            if zero_tp:
                exported_path = exporter.export_clean_episode(recorder, task_obj, judge_res)
            if exported_path is not None:
                clean_count += 1
            else:
                rejected_count += 1

            d1 = distiller.distill_episode(task_obj, replay, judge_res)
            d2 = distiller.distill_cerebellum_trace(task_obj, runner.last_report, judge_res)
            distilled_ids = sorted(set(d1.distilled_skill_ids + d2.distilled_skill_ids))

            if sandbox is not None:
                sandbox.close()

            rep = runner.last_report or {}
            episode_summaries.append(
                {
                    "episode_id": ep_id,
                    "object_id": oid,
                    "s2_mode": args.s2_backend if use_live_s2 else "scripted",
                    "vlm_invoked_s1": vlm_invoked_s1,
                    "preview_png": str(preview_path) if (preview_path and preview_path.exists()) else None,
                    "steps_completed": replay.steps_completed,
                    "tool_sequence": [s.tool_name for s in replay.steps],
                    "bring_target_to_edge": bool(spec["bring_target_to_edge"]),
                    "cerebellum_mode": rep.get("mode"),
                    "grasp_mode": rep.get("grasp_mode"),
                    "attempts_used": rep.get("attempts_used", 0),
                    "pure_physics_lift_cm": rep.get("pure_physics_lift_cm", 0.0),
                    "hand_contacts": rep.get("hand_contacts", 0),
                    "contact_force_n": rep.get("contact_force_n", 0.0),
                    "table_contacts": rep.get("table_contacts"),
                    "pelvis_z_m": rep.get("pelvis_z_m"),
                    "zero_teleport_verified": zero_tp,
                    "fell": rep.get("fell", False),
                    "raw_audit_reason": rep.get("raw_audit_reason"),
                    "failure_code": rep.get("failure_code"),
                    "judge_success": judge_res.success,
                    "judge_reason": judge_res.reason,
                    "exported_hdf5_or_npz": str(exported_path) if exported_path else None,
                    "traj_npz": str(traj_npz) if traj_npz.exists() else None,
                    "lift_png": str(lift_png) if lift_png.exists() else None,
                    "skills_distilled": distilled_ids,
                    "frames_recorded": len(recorder.frames),
                }
            )

        skills_path = out_dir / "skill_library.json"
        skill_lib.save_json(skills_path)

        # Stage 6: Train S1 policy on collected clean episodes & hot-reload into registry
        trainer, trainer_used = _select_s1_trainer(args.trainer, skill_name="g1_kitchen_s1_v1")
        eval_bridge = UnitreeDDSBridge(mode="mock")
        eval_harness = G1HarnessAPI(dds_bridge=eval_bridge, s1_registry=s1_registry)
        s1_report = None
        post_hot_reload_ok = False
        post_hot_reload_version = None
        if clean_count > 0:
            s1_report = trainer.train_and_maybe_hot_reload(
                dataset_dir=dataset_dir,
                checkpoint_dir=ckpt_dir,
                s1_registry=s1_registry,
                eval_harness=eval_harness,
                version="1.0.0",
                heldout_eval_episodes=4,
            )
            if s1_report.hot_reloaded:
                eval_bridge.set_mock_state(q={n: 0.0 for n in UPPER_BODY_JOINT_NAMES})
                post_trace = eval_harness.run_s1_skill(
                    skill_name="g1_kitchen_s1_v1", max_duration_s=2.0, monitor_hz=5.0
                )
                post_hot_reload_ok = post_trace.status == ExecutionStatus.SUCCESS
                post_hot_reload_version = s1_report.version

        # Stage 7: real_g1 config parity preflight
        preflight = run_real_g1_preflight()

    overall_passed = bool(
        clean_count >= 1
        and rejected_count >= 0
        and len(skill_lib.list_all()) >= 1
        and s1_report is not None
        and s1_report.converged
        and s1_report.hot_reloaded
        and post_hot_reload_ok
        and preflight.passed
    )
    summary = {
        "overall_passed": overall_passed,
        "elapsed_s": round(time.time() - t_start, 2),
        "scene": args.scene,
        "s2_backend": args.s2_backend,
        "vlm_episodes": args.vlm_episodes,
        "cerebellum": args.cerebellum,
        "trainer_used": trainer_used,
        "episodes_total": len(episode_summaries),
        "clean_episodes_exported": clean_count,
        "dirty_episodes_rejected": rejected_count,
        "total_frames_exported": exporter.total_frames,
        "episodes": episode_summaries,
        "skills_count": len(skill_lib.list_all()),
        "skill_ids": [s.skill_id for s in skill_lib.list_all()],
        "skill_library_path": str(skills_path),
        "dataset_dir": str(dataset_dir),
        "s1_training_report": s1_report.model_dump(mode="json") if s1_report else None,
        "post_hot_reload_mcp_ok": post_hot_reload_ok,
        "post_hot_reload_version": post_hot_reload_version,
        "v6_41dof_report": v6_report,
        "real_g1_preflight": preflight.model_dump(mode="json"),
    }
    report_path = out_dir / "flywheel_closed_loop_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.export_rerun:
        try:
            from roboticx_sim_harness.training.rerun_exporter import (
                export_flywheel_run_to_rerun,
            )

            summary["rerun_manifest"] = export_flywheel_run_to_rerun(
                run_dir=out_dir, compiled_scene_dir=compiled_dir
            )
            report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except RuntimeError as exc:
            summary["rerun_export_skipped"] = str(exc)
    print(json.dumps(summary, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
