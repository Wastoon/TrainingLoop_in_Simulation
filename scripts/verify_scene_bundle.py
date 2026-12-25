#!/usr/bin/env python3
"""Verify a decoupled PBR visual + compact rigid-box collision SceneAssetBundle.

Examples:
  # Offline config / alignment validation on macOS
  python3 scripts/verify_scene_bundle.py --scene ai043_kitchen --allow-missing-files

  # Remote dev_gpu full verification with compiled MJCF + live Genesis PBR/overlay PNG + settle QC
  python3 scripts/verify_scene_bundle.py \
    --scene ai043_kitchen \
    --output-dir runs/verify_ai043 \
    --run-genesis \
    --run-mujoco
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.backends.genesis_sim_env import GenesisInteractiveSimEnv  # noqa: E402
from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox  # noqa: E402
from roboticx_sim_harness.backends.scene_asset_loader import (  # noqa: E402
    compile_merged_mujoco_scene_mjcf,
    compile_static_collision_mjcf,
    load_scene_asset_bundle,
    load_scene_config,
    validate_visual_collision_alignment,
)
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES  # noqa: E402


def _save_rgb_png(rgb: Any, path: Path) -> Optional[str]:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(str(path))
    return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="", help="Scene preset name or YAML path.")
    parser.add_argument("--pbr-dir", default="", help="Custom PBR GLB directory.")
    parser.add_argument("--compiled-dir", default="", help="Custom compiled collision directory.")
    parser.add_argument("--output-dir", default="", help="Directory for compiled MJCFs and preview PNGs.")
    parser.add_argument("--allow-missing-files", action="store_true", help="Warn instead of failing on missing asset files.")
    parser.add_argument("--run-genesis", action="store_true", help="Run live Genesis PBR + overlay check when installed.")
    parser.add_argument("--run-mujoco", action="store_true", help="Run MuJoCo dry-run check against compiled scene.")
    parser.add_argument("--settle-steps", type=int, default=250, help="Physics settle steps for Genesis QC.")
    parser.add_argument("--max-drift-m", type=float, default=0.05, help="Max allowed object drift during settle QC.")
    args = parser.parse_args()

    if not args.scene and not (args.pbr_dir or args.compiled_dir):
        parser.error("Provide either --scene or at least one of --pbr-dir / --compiled-dir.")

    if args.scene:
        bundle = load_scene_config(args.scene, allow_missing_files=True)
    else:
        bundle = load_scene_asset_bundle(
            pbr_glb_dir=args.pbr_dir or None,
            compiled_scene_dir=args.compiled_dir or None,
            allow_missing_files=True,
        )

    report = validate_visual_collision_alignment(
        bundle,
        require_files_exist=not args.allow_missing_files,
    )

    compiled_outputs: Dict[str, str] = {}
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        static_xml = out_dir / f"{bundle.scene_id}_static_colliders.xml"
        compile_static_collision_mjcf(bundle, output_path=static_xml)
        compiled_outputs["static_collision_mjcf"] = str(static_xml)

        robot_mjcf = REPO_ROOT / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"
        if robot_mjcf.exists():
            merged_xml = out_dir / f"{bundle.scene_id}_merged_mujoco.xml"
            compile_merged_mujoco_scene_mjcf(
                robot_mjcf_path=robot_mjcf,
                bundle=bundle,
                output_path=merged_xml,
            )
            compiled_outputs["merged_mujoco_mjcf"] = str(merged_xml)

    mujoco_check: Optional[Dict[str, Any]] = None
    if args.run_mujoco:
        sandbox = MuJoCoDryRunSandbox(scene_bundle=bundle)
        q_zero = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
        diag = sandbox.dry_run_waypoints([q_zero])
        mujoco_check = {
            "backend_used": sandbox.backend_name,
            "passed": diag.passed,
            "error_code": diag.error_code.value,
            "message": diag.message,
            "min_clearance_m": diag.min_clearance_m,
        }
        sandbox.close()

    genesis_check: Optional[Dict[str, Any]] = None
    if args.run_genesis:
        with contextlib.redirect_stdout(sys.stderr):
            q_zero = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
            env = GenesisInteractiveSimEnv(
                scene_bundle=bundle,
                show_collision_overlay=False,
                prefer_genesis=True,
            )
            pbr_png: Optional[str] = None
            if args.output_dir:
                frame = env.capture_frame("head_rgbd", q_zero)
                pbr_png = _save_rgb_png(frame.rgb, Path(args.output_dir) / f"{bundle.scene_id}_pbr_head.png")
            settle = env.run_physics_settle_qc(
                steps=args.settle_steps,
                max_drift_m=args.max_drift_m,
            )
            backend_name = env.backend_name
            is_live = env.is_live
            init_err = env.init_error
            env.close()

            overlay_png: Optional[str] = None
            if args.output_dir and is_live:
                env_ov = GenesisInteractiveSimEnv(
                    scene_bundle=bundle,
                    show_collision_overlay=True,
                    prefer_genesis=True,
                )
                frame_ov = env_ov.capture_frame("head_rgbd", q_zero)
                overlay_png = _save_rgb_png(
                    frame_ov.rgb,
                    Path(args.output_dir) / f"{bundle.scene_id}_overlay_head.png",
                )
                env_ov.close()

        genesis_check = {
            "backend_used": backend_name,
            "is_live": is_live,
            "init_error": init_err,
            "settle_qc": settle,
            "pbr_head_png": pbr_png,
            "overlay_head_png": overlay_png,
        }

    summary: Dict[str, Any] = {
        "scene_id": bundle.scene_id,
        "display_name": bundle.display_name,
        "static_visual_glb": str(bundle.static_visual_glb) if bundle.static_visual_glb else None,
        "hdri_path": str(bundle.hdri_path) if bundle.hdri_path else None,
        "esdf_path": str(bundle.esdf_path) if bundle.esdf_path else None,
        "alignment": report.model_dump(mode="json"),
        "compiled_outputs": compiled_outputs,
    }
    if mujoco_check is not None:
        summary["mujoco_check"] = mujoco_check
    if genesis_check is not None:
        summary["genesis_check"] = genesis_check

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
