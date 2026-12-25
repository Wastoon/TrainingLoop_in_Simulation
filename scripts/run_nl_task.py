#!/usr/bin/env python3
"""Run a free-form natural language task on Unitree G1 (Genesis / MuJoCo / DDS / real_g1).

Examples:
  # DevBox local vLLM VLM + Genesis GPU PBR Rasterizer tabletop scene
  python3 scripts/run_nl_task.py \
    --task "Locate the occluded ceramic mug, inspect it, and grasp it safely" \
    --s2-backend local_vllm --sim-backend genesis --output-dir runs/nl_mug_genesis

  # DevBox local vLLM VLM + real MuJoCo interactive tabletop scene
  python3 scripts/run_nl_task.py \
    --task "Locate the occluded ceramic mug, inspect it, and grasp it safely" \
    --s2-backend local_vllm --sim-backend mujoco --output-dir runs/nl_mug

  # DeepSeek API or internal OpenAI-compatible VLM endpoint
  python3 scripts/run_nl_task.py --task "Open the cabinet door" --s2-backend deepseek
  python3 scripts/run_nl_task.py --task "Pull the drawer open" --s2-backend openai_internal

  # Local smoke test with deterministic scripted backend
  python3 scripts/run_nl_task.py --task "Inspect and grasp the mug" --s2-backend scripted --sim-backend mock
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
from typing import Any, Dict, Optional
import zlib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge  # noqa: E402
from roboticx_sim_harness.backends.genesis_sim_env import (  # noqa: E402
    GenesisInteractiveSimEnv,
)
from roboticx_sim_harness.backends.mujoco_sandbox import (  # noqa: E402
    MuJoCoDryRunSandbox,
)
from roboticx_sim_harness.backends.mujoco_sim_env import (  # noqa: E402
    MuJoCoInteractiveSimEnv,
    PhysicalAndVLMTaskJudge,
)
from roboticx_sim_harness.backends.omni_nsm_cerebellum import (  # noqa: E402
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
from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.core.perception_stub import (  # noqa: E402
    SceneObjectRecord,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.schemas import Pose6D  # noqa: E402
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
    S2SkillDistiller,
    SidecarEpisodeRecorder,
)


def encode_rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB image to valid PNG bytes (PIL or pure-stdlib fallback)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")
    try:
        from PIL import Image  # type: ignore[import-not-found]

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        height, width, _ = arr.shape
        raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))

        def _chunk(chunk_type: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw, level=6))
            + _chunk(b"IEND", b"")
        )


def encode_rgb_to_png_base64(rgb: np.ndarray) -> str:
    """Encode an (H, W, 3) uint8 RGB frame to base64 PNG string for multimodal VLM APIs."""
    return base64.b64encode(encode_rgb_to_png_bytes(rgb)).decode("ascii")


def _default_scripted_nl_policy(task_text: str, cerebellum: str = "none", target_object_id: str = "mug_01"):
    del task_text
    if cerebellum == "v7":
        plan = [
            ("scan_environment", {"camera_ids": ["head_rgbd"]}),
            ("locate_object_3d", {"object_query": target_object_id}),
            (
                "run_s1_skill",
                {"skill_name": "dexgrasp_v7_pick_lift", "target_object_id": target_object_id},
            ),
        ]
    else:
        plan = [
            ("scan_environment", {"camera_ids": ["head_rgbd"]}),
            ("locate_object_3d", {"object_query": "mug_01"}),
            ("move_arm_to_inspect", {"arm": "left", "target_point_pelvis": [0.42, 0.14, 0.18], "distance_m": 0.20, "duration_s": 0.3, "avoid_obstacles": False}),
            ("move_eef", {"arm": "left", "target_pose": {"x": 0.33, "y": 0.15, "z": 0.18}, "duration_s": 0.3, "avoid_obstacles": False}),
            ("set_hand", {"arm": "left", "preset": "power_grasp", "torque_limit_nm": 4.0}),
        ]

    def _fn(turn: int, messages: Any, tools: Any) -> S2Response:
        del messages, tools
        if turn >= len(plan):
            return S2Response(content="Task finished.", tool_calls=[], finish_reason="stop")
        name, args = plan[turn]
        return S2Response(
            content=f"Step {turn + 1}: {name}",
            tool_calls=[S2ToolCall(call_id=f"nl_{turn + 1}", name=name, arguments=args)],
        )

    return _fn


class _CerebellumDeltaOverlayEnv:
    """Thin view merging real Omni-NSM v7 pure-physics object lift deltas into PhysicalAndVLMTaskJudge."""

    def __init__(self, base_env: Any, runner: TrueContactInspireSceneRunner) -> None:
        self._base_env = base_env
        self._runner = runner

    def get_physical_deltas(self) -> Dict[str, float]:
        merged = dict(self._base_env.get_physical_deltas())
        for k, v in self._runner.last_deltas.items():
            merged[k] = float(v)
        return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Natural language task instruction.")
    parser.add_argument(
        "--s2-backend",
        choices=["local_vllm", "deepseek", "openai", "openai_internal", "scripted"],
        default="local_vllm",
    )
    parser.add_argument(
        "--sim-backend",
        choices=["genesis", "mujoco", "mock", "sim_dds", "real_g1"],
        default="mujoco",
    )
    parser.add_argument("--n-envs", type=int, default=1, help="Parallel env count (Genesis backend).")
    parser.add_argument(
        "--scene",
        default="",
        help="Optional scene preset name (e.g. ai043_kitchen, usd_3fo4_studio) or YAML path.",
    )
    parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="Enable visual domain randomization (exposure/tint jitter).",
    )
    parser.add_argument(
        "--no-coacd",
        action="store_true",
        help="Disable runtime CoACD convex decomposition for dynamic GLBs (faster startup).",
    )
    parser.add_argument(
        "--cerebellum",
        choices=["none", "v7"],
        default="none",
        help="Enable Omni-NSM v7 + DexGraspAnything-Inspire + v6.1 41-DoF S1 skills.",
    )
    parser.add_argument(
        "--target-object-id",
        default="",
        help="Explicit dynamic target object ID for scene grasp/lift.",
    )
    parser.add_argument(
        "--bring-target-to-edge",
        action="store_true",
        help="If the target object is natively unreachable behind a wide counter, place it at the counter edge before step 0 (still zero teleport during grasp/lift).",
    )
    parser.add_argument(
        "--max-steps", type=int, default=20
    )
    parser.add_argument("--recording-hz", type=float, default=30.0)
    parser.add_argument("--skill-library", default="", help="Optional JSON path to load/update SkillLibrary.")
    parser.add_argument("--output-dir", default="", help="Optional dir to save replay, episode, and updated skills.")
    parser.add_argument("--use-vlm-judge", action="store_true", help="Enable VLM-as-a-Judge fallback.")
    args = parser.parse_args()

    # Load SkillLibrary
    if args.skill_library and Path(args.skill_library).exists():
        skill_lib = SkillLibrary.load_json(args.skill_library)
    else:
        skill_lib = SkillLibrary.with_default_skills()

    # Build Layer 1 DDS bridge & interactive environment
    dds_mode = "mock" if args.sim_backend in ("genesis", "mujoco", "mock") else args.sim_backend
    if dds_mode == "real_g1":
        cfg_backend = "real_g1"
    elif args.sim_backend == "genesis":
        cfg_backend = "sim_genesis"
    elif args.cerebellum == "v7":
        cfg_backend = "sim_mujoco_inspire_v7"
    else:
        cfg_backend = "sim_mujoco"
    harness_cfg = load_harness_config(backend=cfg_backend, s2_model="local_vllm")
    bridge = UnitreeDDSBridge(
        mode=dds_mode,
        domain_id=harness_cfg.backend.dds.domain_id,
        network_interface=harness_cfg.backend.dds.network_interface,
        lowstate_topic=harness_cfg.backend.dds.lowstate_topic,
        arm_sdk_topic=harness_cfg.backend.dds.arm_sdk_topic,
        inspire_cmd_topic=harness_cfg.backend.dds.inspire_cmd_topic,
        inspire_state_topic=harness_cfg.backend.dds.inspire_state_topic,
        control_hz=harness_cfg.backend.dds.control_hz,
    )
    scene_bundle: Optional[SceneAssetBundle] = None
    if args.scene:
        scene_bundle = load_scene_config(args.scene, allow_missing_files=True)

    sim_env: Any
    with contextlib.redirect_stdout(sys.stderr):
        if args.sim_backend == "genesis":
            sim_env = GenesisInteractiveSimEnv(
                prefer_genesis=True,
                n_envs=args.n_envs,
                backend_device=harness_cfg.backend.sim.backend_device,
                renderer=harness_cfg.backend.sim.renderer,
                antialiasing=harness_cfg.backend.sim.antialiasing,
                domain_randomization=args.domain_randomization
                or harness_cfg.backend.sim.domain_randomization,
                scene_bundle=scene_bundle,
                use_static_collision_boxes=bool(
                    scene_bundle.metadata.get("use_static_collision_boxes", True)
                )
                if scene_bundle is not None
                else True,
                use_coacd_for_dynamic=(not args.no_coacd)
                and bool(scene_bundle.metadata.get("use_coacd_for_dynamic", True))
                if scene_bundle is not None
                else (not args.no_coacd),
            )
        else:
            sim_env = MuJoCoInteractiveSimEnv(
                prefer_mujoco=(args.sim_backend == "mujoco"),
                scene_bundle=scene_bundle,
            )
    if scene_bundle is not None and scene_bundle.dynamic_objects:
        syn_objs = bundle_to_synthetic_objects(scene_bundle)
        perception_records = [
            SceneObjectRecord(
                object_id=o.object_id,
                label=o.label,
                pose_pelvis=o.pose_pelvis,
                occlusion_ratio=0.25,
                pose_uncertainty_m=0.02,
            )
            for o in syn_objs
        ]
    else:
        perception_records = [
            SceneObjectRecord(
                object_id="mug_01",
                label="ceramic mug",
                pose_pelvis=Pose6D(x=0.35, y=0.14, z=0.18),
                occlusion_ratio=0.65,
                pose_uncertainty_m=0.04,
            ),
            SceneObjectRecord(
                object_id="cabinet_door_handle",
                label="cabinet door handle",
                pose_pelvis=Pose6D(x=0.34, y=-0.15, z=0.18),
                occlusion_ratio=0.10,
                hinge_pivot_pelvis=(0.38, -0.32, 0.18),
                hinge_axis_pelvis=(0.0, 0.0, 1.0),
            ),
        ]
    perception = SimScenePerceptionProvider(objects=perception_records)
    sandbox = MuJoCoDryRunSandbox(scene_bundle=scene_bundle) if scene_bundle is not None else None
    harness = G1HarnessAPI(
        dds_bridge=bridge,
        sandbox=sandbox,
        perception_provider=perception,
        max_history_image_steps=3,
    )

    target_obj_id = args.target_object_id or "mug_01"
    target_obj_label = "ceramic mug"
    target_obj_pose = Pose6D(x=0.35, y=0.14, z=0.18)
    if scene_bundle is not None and scene_bundle.dynamic_objects:
        if args.target_object_id:
            preferred = next(
                (o for o in scene_bundle.dynamic_objects if o.object_id == args.target_object_id),
                scene_bundle.dynamic_objects[0],
            )
        else:
            preferred = next(
                (o for o in scene_bundle.dynamic_objects if "moka" in o.object_id or "mug" in o.object_id),
                scene_bundle.dynamic_objects[0],
            )
        target_obj_id = preferred.object_id
        target_obj_label = preferred.label
        target_obj_pose = next(
            (r.pose_pelvis for r in perception_records if r.object_id == target_obj_id),
            target_obj_pose,
        )

    cerebellum_runner: Optional[TrueContactInspireSceneRunner] = None
    v6_report: Optional[Dict[str, Any]] = None
    if args.cerebellum == "v7":
        compiled_dir = (
            scene_bundle.metadata.get("compiled_dir")
            or (
                str(scene_bundle.source_compiled_path.parent)
                if scene_bundle.source_compiled_path is not None
                else None
            )
            if scene_bundle is not None
            else None
        )
        cerebellum_runner = TrueContactInspireSceneRunner(
            compiled_scene_dir=compiled_dir,
            default_object_id=target_obj_id,
        )
        lift_png = (Path(args.output_dir) / "lift_mid_air.png") if args.output_dir else None
        traj_npz = (Path(args.output_dir) / "traj_41dof_25hz.npz") if args.output_dir else None
        harness.s1_registry.register(
            DexGraspV7PickLiftSkill(
                runner=cerebellum_runner,
                max_attempts=3,
                bring_target_to_edge=args.bring_target_to_edge,
                render_lift_png=lift_png,
                export_npz_path=traj_npz,
            )
        )
        harness.s1_registry.register(OmniNSMv641DoFSkill())
        v6_report = cerebellum_runner.verify_v6_41dof_skill(n_iters=20)

    frames_dir: Optional[Path] = None
    if args.output_dir:
        frames_dir = Path(args.output_dir) / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
    capture_counter = {"idx": 0}

    def _capture_hook(tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, str]:
        capture_counter["idx"] += 1
        step_idx = capture_counter["idx"]
        q_upper = bridge.get_lowstate()["upper_body_q"]
        cam_names = ["head_rgbd"]
        if tool_name == "move_arm_to_inspect":
            arm = str(tool_args.get("arm", "left"))
            if arm in ("left", "right"):
                cam_names.append(f"{arm}_wrist_rgbd")
        encoded: Dict[str, str] = {}
        for cam in cam_names:
            frame = sim_env.capture_frame(cam, q_upper)
            png_bytes = encode_rgb_to_png_bytes(frame.rgb)
            if frames_dir is not None:
                (frames_dir / f"step_{step_idx:02d}_{cam}.png").write_bytes(png_bytes)
            encoded[cam] = base64.b64encode(png_bytes).decode("ascii")
        return encoded

    gateway = G1MCPGateway(
        harness=harness,
        skill_library=skill_lib,
        max_history_image_steps=3,
        image_hook=_capture_hook,
    )
    client = InProcessMCPClient(gateway)

    if args.s2_backend == "scripted":
        s2_backend = ScriptedS2Backend(
            _default_scripted_nl_policy(
                args.task,
                cerebellum=args.cerebellum,
                target_object_id=target_obj_id,
            )
        )
    else:
        s2_backend = create_s2_backend(provider=args.s2_backend)

    recorder = SidecarEpisodeRecorder(recording_hz=args.recording_hz)
    pseudo_task = CurriculumTask(
        task_id="nl_task_001",
        task_family="occlusion_grasp",
        split="train",
        instruction=args.task,
        target_object_id=target_obj_id,
        target_label=target_obj_label,
        target_pose_pelvis=target_obj_pose,
        occluded=True,
        occlusion_ratio=0.65,
    )
    recorder.start_episode("nl_ep_0001", pseudo_task)

    def _on_step(step_rec: Any) -> None:
        cur_q = bridge.get_lowstate()["upper_body_q"]
        sim_env.step_physics(cur_q, steps=10)
        recorder.capture_step(bridge, action_q_dict=cur_q, repeat_ticks=2)

    with contextlib.redirect_stdout(sys.stderr):
        orchestrator = HeadlessOrchestrator(
            mcp_client=client, s2_backend=s2_backend, max_history_image_steps=3
        )
        replay = orchestrator.run_episode(
            task_prompt=args.task,
            max_steps=args.max_steps,
            on_step=_on_step,
        )

        judge_env = (
            _CerebellumDeltaOverlayEnv(sim_env, cerebellum_runner)
            if cerebellum_runner is not None
            else sim_env
        )
        judge = PhysicalAndVLMTaskJudge(
            sim_env=judge_env,
            vlm_backend=s2_backend if (args.use_vlm_judge and args.s2_backend != "scripted") else None,
        )
        judge_res = judge.evaluate(args.task, replay, task_id=pseudo_task.task_id)
        distill = S2SkillDistiller(skill_lib).distill_episode(pseudo_task, replay, judge_res)

        replay_path: Optional[str] = None
        exported_path: Optional[str] = None
        if args.output_dir:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            rp = replay.save_jsonl(out / "replay.jsonl")
            replay_path = str(rp)
            exporter = LeRobotDatasetExporter(out / "dataset", fps=args.recording_hz)
            ep = exporter.export_clean_episode(recorder, pseudo_task, judge_res)
            exported_path = str(ep) if ep is not None else None
            skill_lib.save_json(out / "skill_library.json")

        sim_env_backend = sim_env.backend_name
        sim_env.close()
        if sandbox is not None:
            sandbox.close()
    summary = {
        "task": args.task,
        "scene": scene_bundle.scene_id if scene_bundle is not None else None,
        "target_object_id": target_obj_id,
        "cerebellum": args.cerebellum,
        "s2_backend": args.s2_backend,
        "sim_env_backend": sim_env_backend,
        "dds_mode": bridge.mode,
        "hand_type": harness_cfg.backend.dds.hand_type,
        "steps_completed": replay.steps_completed,
        "finished_reason": replay.finished_reason,
        "judge": judge_res.model_dump(mode="json"),
        "cerebellum_report": cerebellum_runner.last_report if cerebellum_runner is not None else None,
        "v6_41dof_report": v6_report,
        "skills_distilled": distill.distilled_skill_ids,
        "episode_exported": exported_path,
        "replay_path": replay_path,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
