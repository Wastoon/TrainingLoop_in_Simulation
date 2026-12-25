"""Rerun.io (.rrd) interactive exporter modeled after OmniEmbodiedAISimulation (w17/w23).

Entity hierarchy (Z-up right-handed, 25 Hz ``sim_time`` + ``frame`` timelines):
  - ``world/scene/surfaces``: counter / support-surface 3D boxes from ``compiled_scene.json``
  - ``world/scene/fullmesh_colliders``: static collision boxes (up to 115 boxes)
  - ``world/robot/full_trajectory``: static pelvis XY/Z trajectory strip
  - ``world/robot/skeleton_29dof_inspire5f``: 29-DoF body + Inspire 5-finger skeleton links
  - ``world/objects/live_interactive_objects``: target object box (amber -> magenta when held)
  - ``world/objects/target_trajectory``: target object 3D trail
  - ``telemetry/object_z_m``, ``telemetry/object_lift_cm``, ``telemetry/pelvis_z_m``,
    ``telemetry/inspire_finger_aperture_cm``, ``telemetry/holding_target``,
    ``telemetry/joints/<joint_name>``, ``telemetry/phase``
  - ``cameras/preview/rgb`` (frame 0), ``cameras/lift_apex/rgb`` (apex frame)
  - ``flywheel/episode_summary``: Markdown summary report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import rerun as rr_default  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS fallback
    rr_default = None

try:
    from PIL import Image  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    Image = None


# Canonical G1 29-DoF + Inspire 5-finger bone pairs matching OmniEmbodiedAISimulation w17/w23
G1_29_INSPIRE_BONES: List[Tuple[str, str]] = [
    ("pelvis", "left_hip_pitch_link"),
    ("left_hip_pitch_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_pitch_link"),
    ("right_hip_pitch_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("pelvis", "waist_yaw_link"),
    ("waist_yaw_link", "torso_link"),
    ("torso_link", "left_shoulder_pitch_link"),
    ("left_shoulder_pitch_link", "left_elbow_link"),
    ("left_elbow_link", "L_hand_base_link"),
    ("L_hand_base_link", "L_thumb_distal"),
    ("L_hand_base_link", "L_index_intermediate"),
    ("L_hand_base_link", "L_middle_intermediate"),
    ("torso_link", "right_shoulder_pitch_link"),
    ("right_shoulder_pitch_link", "right_elbow_link"),
    ("right_elbow_link", "R_hand_base_link"),
    ("R_hand_base_link", "R_thumb_distal"),
    ("R_hand_base_link", "R_index_intermediate"),
    ("R_hand_base_link", "R_middle_intermediate"),
]

KEY_TELEMETRY_JOINTS: Tuple[str, ...] = (
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_joint",
    "L_index_proximal_joint",
    "R_index_proximal_joint",
)


def _require_rr(rr_module: Optional[Any]) -> Any:
    mod = rr_module if rr_module is not None else rr_default
    if mod is None:
        raise RuntimeError(
            "Rerun export requires `rerun-sdk` (install with `pip install rerun-sdk`)."
        )
    return mod


def _load_rgb_image(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    if Image is None:
        return None
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_compiled_scene(
    compiled_scene_dir: Optional[Union[str, Path]],
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    if not compiled_scene_dir:
        return {}, {}
    cdir = Path(compiled_scene_dir).expanduser()
    cjson = cdir / "compiled_scene.json"
    if not cjson.exists():
        return {}, {}
    compiled = json.loads(cjson.read_text(encoding="utf-8"))
    half_sizes: Dict[str, List[float]] = {}
    for item in compiled.get("interactive_objects", []):
        oid = str(item.get("id", ""))
        hs = item.get("half_size")
        if oid and hs is not None and len(hs) >= 3:
            half_sizes[oid] = [float(hs[0]), float(hs[1]), float(hs[2])]
        elif oid and item.get("size_m") is not None and len(item["size_m"]) >= 3:
            sz = item["size_m"]
            half_sizes[oid] = [float(sz[0]) * 0.5, float(sz[1]) * 0.5, float(sz[2]) * 0.5]
    return compiled, half_sizes


def _log_static_scene(rr: Any, compiled: Mapping[str, Any]) -> None:
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    surfaces = compiled.get("surfaces", [])
    if surfaces:
        sc_c: List[List[float]] = []
        sc_h: List[List[float]] = []
        sc_l: List[str] = []
        for s in surfaces:
            c = s.get("center") or s.get("center_m")
            h = s.get("half_size") or s.get("half_extents")
            if c is not None and h is not None:
                sc_c.append([float(c[0]), float(c[1]), float(c[2])])
                sc_h.append([float(h[0]), float(h[1]), float(h[2])])
                sc_l.append(str(s.get("id", s.get("name", "surface"))))
        if sc_c:
            rr.log(
                "world/scene/surfaces",
                rr.Boxes3D(
                    centers=sc_c,
                    half_sizes=sc_h,
                    labels=sc_l,
                    colors=[[70, 165, 240, 120]] * len(sc_c),
                ),
                static=True,
            )

    colliders = compiled.get("voxel_colliders", [])
    if colliders:
        oc: List[List[float]] = []
        oh: List[List[float]] = []
        ocol: List[List[int]] = []
        for box in colliders[:160]:
            c = box.get("center") or box.get("center_m")
            h = box.get("half_size") or box.get("half_extents")
            if c is None or h is None:
                continue
            oc.append([float(c[0]), float(c[1]), float(c[2])])
            oh.append([float(h[0]), float(h[1]), float(h[2])])
            ocol.append([145, 130, 115, 70])
        if oc:
            rr.log(
                "world/scene/fullmesh_colliders",
                rr.Boxes3D(centers=oc, half_sizes=oh, colors=ocol),
                static=True,
            )


def _resolve_bone_indices(body_names: Sequence[str]) -> List[Tuple[int, int]]:
    name_to_idx = {str(n): i for i, n in enumerate(body_names)}
    pairs: List[Tuple[int, int]] = []
    for a, b in G1_29_INSPIRE_BONES:
        if a in name_to_idx and b in name_to_idx:
            pairs.append((name_to_idx[a], name_to_idx[b]))
    return pairs


def _build_episode_markdown(
    episode_id: str,
    target_id: str,
    n_frames: int,
    fps: float,
    lift_peak_cm: float,
    episode_meta: Optional[Mapping[str, Any]],
    flywheel_report: Optional[Mapping[str, Any]],
) -> str:
    lines = [
        f"# {episode_id}",
        "",
        f"- **Target Object**: `{target_id}`",
        f"- **Frames**: `{n_frames}` ({n_frames / max(fps, 1e-3):.2f} s @ {fps:.0f} Hz)",
        f"- **Peak Pure-Physics Lift**: `{lift_peak_cm:+.2f} cm`",
    ]
    if episode_meta:
        lines.extend(
            [
                f"- **S2 Backend**: `{episode_meta.get('s2_mode', 'unknown')}` (tools: `{episode_meta.get('tool_sequence', [])}`)",
                f"- **Grasp Mode**: `{episode_meta.get('grasp_mode', 'unknown')}` (attempts: `{episode_meta.get('attempts_used', 0)}`)",
                f"- **Hand Contacts / Force**: `{episode_meta.get('hand_contacts', 0)}` / `{episode_meta.get('contact_force_n', 0.0)} N` (table contacts: `{episode_meta.get('table_contacts')}`)",
                f"- **Zero Teleport Verified**: `{episode_meta.get('zero_teleport_verified', True)}` | **Fell**: `{episode_meta.get('fell', False)}`",
                f"- **Judge Success**: `{episode_meta.get('judge_success')}` — {episode_meta.get('judge_reason', '')}",
            ]
        )
    if flywheel_report:
        s1 = flywheel_report.get("s1_training_report") or {}
        if s1:
            lines.extend(
                [
                    "",
                    "## Flywheel S1 Training",
                    f"- **Policy**: `{s1.get('skill_name')}` v`{s1.get('version')}` (`{s1.get('policy_family')}`)",
                    f"- **Loss**: `{s1.get('initial_loss')}` -> `{s1.get('final_loss')}` (`-{s1.get('loss_reduction_pct')}%`)",
                    f"- **Hot Reloaded**: `{s1.get('hot_reloaded')}` (heldout SR: `{s1.get('heldout_success_rate')}`)",
                ]
            )
    return "\n".join(lines)


def _log_trajectory_segment(
    rr: Any,
    tr: Mapping[str, np.ndarray],
    half_sizes: Mapping[str, List[float]],
    frame_offset: int,
    fps: float,
    episode_id: str,
    jpeg_quality: int,
    preview_png_path: Optional[Path] = None,
    lift_png_path: Optional[Path] = None,
) -> Dict[str, Any]:
    bpos = np.asarray(tr["body_pos"], dtype=np.float32)
    base_pos = np.asarray(tr["base_pos"], dtype=np.float32)
    opos = np.asarray(tr["box_pos"], dtype=np.float32)
    q41 = np.asarray(tr["qpos_41"], dtype=np.float32)
    holding = (
        np.asarray(tr["holding_flag"], dtype=np.int8)
        if "holding_flag" in tr
        else np.zeros(bpos.shape[0], dtype=np.int8)
    )
    fing_ap = (
        np.asarray(tr["finger_aperture_cm"], dtype=np.float32)
        if "finger_aperture_cm" in tr
        else np.zeros(bpos.shape[0], dtype=np.float32)
    )
    phases = (
        [str(x) for x in tr["phase_labels"]]
        if "phase_labels" in tr
        else ["exec"] * bpos.shape[0]
    )
    joint_names_41 = [str(x) for x in tr["joint_names_41"]]
    body_names = [str(x) for x in tr["body_names"]]
    target_id = str(tr["object_id"][0]) if "object_id" in tr else episode_id
    j2i = {n: i for i, n in enumerate(joint_names_41)}
    bones = _resolve_bone_indices(body_names)
    obj_hs = half_sizes.get(target_id, [0.09, 0.09, 0.12])
    z0 = float(opos[0, 2])
    n_frames = int(bpos.shape[0])

    rr.log(
        "world/robot/full_trajectory",
        rr.LineStrips3D([base_pos.tolist()], colors=[[40, 235, 175]], radii=[0.016]),
        static=(frame_offset == 0 and episode_id != "combined"),
    )
    rr.log(
        "world/objects/target_trajectory",
        rr.LineStrips3D([opos.tolist()], colors=[[255, 170, 50]], radii=[0.012]),
        static=(frame_offset == 0 and episode_id != "combined"),
    )

    last_phase: Optional[str] = None
    for fi in range(n_frames):
        g_idx = frame_offset + fi
        rr.set_time("sim_time", duration=float(g_idx) / fps)
        rr.set_time("frame", sequence=int(g_idx))

        if bones:
            lp = bpos[fi]
            rr.log(
                "world/robot/skeleton_29dof_inspire5f",
                rr.LineStrips3D(
                    [[lp[a].tolist(), lp[b].tolist()] for a, b in bones],
                    colors=[[220, 235, 250]],
                    radii=[0.018],
                ),
            )

        is_held = int(holding[fi]) > 0
        rr.log(
            "world/objects/live_interactive_objects",
            rr.Boxes3D(
                centers=[opos[fi].tolist()],
                half_sizes=[obj_hs],
                labels=[f"TRUE_CONTACT_HELD ({target_id})" if is_held else target_id],
                colors=[[255, 64, 112, 230] if is_held else [255, 210, 64, 210]],
            ),
        )

        lift_cm = float((opos[fi, 2] - z0) * 100.0)
        rr.log("telemetry/object_z_m", rr.Scalars(float(opos[fi, 2])))
        rr.log("telemetry/object_lift_cm", rr.Scalars(lift_cm))
        rr.log("telemetry/pelvis_z_m", rr.Scalars(float(base_pos[fi, 2])))
        rr.log("telemetry/inspire_finger_aperture_cm", rr.Scalars(float(fing_ap[fi])))
        rr.log("telemetry/holding_target", rr.Scalars(float(holding[fi])))

        for jn in KEY_TELEMETRY_JOINTS:
            if jn in j2i and j2i[jn] < q41.shape[1]:
                rr.log(f"telemetry/joints/{jn}", rr.Scalars(float(q41[fi, j2i[jn]])))

        cur_phase = phases[fi]
        if cur_phase != last_phase:
            rr.log("telemetry/phase", rr.TextLog(f"[{episode_id}] {cur_phase}"))
            last_phase = cur_phase

    if preview_png_path is not None:
        img = _load_rgb_image(preview_png_path)
        if img is not None:
            rr.set_time("sim_time", duration=float(frame_offset) / fps)
            rr.set_time("frame", sequence=int(frame_offset))
            rr.log(
                "cameras/preview/rgb",
                rr.Image(img).compress(jpeg_quality=jpeg_quality),
            )

    if lift_png_path is not None:
        img = _load_rgb_image(lift_png_path)
        if img is not None:
            apex_idx = frame_offset + max(0, n_frames - 1)
            rr.set_time("sim_time", duration=float(apex_idx) / fps)
            rr.set_time("frame", sequence=int(apex_idx))
            rr.log(
                "cameras/lift_apex/rgb",
                rr.Image(img).compress(jpeg_quality=jpeg_quality),
            )

    return {
        "episode_id": episode_id,
        "target_id": target_id,
        "frames": n_frames,
        "bones_logged": len(bones),
        "lift_peak_cm": round(float(np.max((opos[:, 2] - z0) * 100.0)), 2),
        "lift_end_cm": round(float((opos[-1, 2] - z0) * 100.0), 2),
    }


def export_episode_to_rrd(
    traj_npz_path: Union[str, Path],
    out_rrd_path: Union[str, Path],
    compiled_scene_dir: Optional[Union[str, Path]] = None,
    episode_meta: Optional[Mapping[str, Any]] = None,
    flywheel_report: Optional[Mapping[str, Any]] = None,
    preview_png_path: Optional[Union[str, Path]] = None,
    lift_png_path: Optional[Union[str, Path]] = None,
    fps: float = 25.0,
    jpeg_quality: int = 75,
    rr_module: Optional[Any] = None,
) -> Dict[str, Any]:
    """Export one 25 Hz 41-DoF NPZ trajectory into a self-contained Rerun ``.rrd`` file."""
    rr = _require_rr(rr_module)
    npz_path = Path(traj_npz_path)
    out_path = Path(out_rrd_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ep_id = str((episode_meta or {}).get("episode_id") or npz_path.stem)

    compiled, half_sizes = _load_compiled_scene(compiled_scene_dir)
    rr.init(f"RoboticX_G1_{ep_id}", spawn=False)
    rr.save(str(out_path))
    _log_static_scene(rr, compiled)

    with np.load(str(npz_path), allow_pickle=True) as raw:
        tr = {k: np.array(raw[k]) for k in raw.files}

    seg = _log_trajectory_segment(
        rr=rr,
        tr=tr,
        half_sizes=half_sizes,
        frame_offset=0,
        fps=float(fps),
        episode_id=ep_id,
        jpeg_quality=int(jpeg_quality),
        preview_png_path=Path(preview_png_path) if preview_png_path else None,
        lift_png_path=Path(lift_png_path) if lift_png_path else None,
    )

    md = _build_episode_markdown(
        episode_id=ep_id,
        target_id=seg["target_id"],
        n_frames=seg["frames"],
        fps=float(fps),
        lift_peak_cm=seg["lift_peak_cm"],
        episode_meta=episode_meta,
        flywheel_report=flywheel_report,
    )
    rr.log(
        "flywheel/episode_summary",
        rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN),
        static=True,
    )

    size_bytes = out_path.stat().st_size if out_path.exists() else 0
    return {
        **seg,
        "rrd_path": str(out_path),
        "size_bytes": int(size_bytes),
    }


def export_flywheel_run_to_rerun(
    run_dir: Union[str, Path],
    compiled_scene_dir: Optional[Union[str, Path]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    fps: float = 25.0,
    jpeg_quality: int = 75,
    rr_module: Optional[Any] = None,
) -> Dict[str, Any]:
    """Export per-episode + combined multi-episode Rerun ``.rrd`` files for a flywheel run."""
    rr = _require_rr(rr_module)
    root = Path(run_dir)
    report_path = root / "flywheel_closed_loop_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing flywheel report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    target_dir = Path(out_dir) if out_dir is not None else (root / "rerun")
    target_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_maybe(p_str: Optional[str]) -> Optional[Path]:
        if not p_str:
            return None
        p = Path(p_str)
        if p.exists():
            return p
        rel = root / p.name
        if rel.exists():
            return rel
        # Handle relative paths stored from repo root
        alt = root.parent.parent / p
        return alt if alt.exists() else None

    exported_eps: List[Dict[str, Any]] = []
    valid_specs: List[Tuple[Dict[str, Any], Path, Optional[Path], Optional[Path]]] = []
    for ep in report.get("episodes", []):
        npz_p = _resolve_maybe(ep.get("traj_npz"))
        if npz_p is None:
            continue
        prev_p = _resolve_maybe(ep.get("preview_png"))
        lift_p = _resolve_maybe(ep.get("lift_png"))
        out_rrd = target_dir / f"{ep['episode_id']}.rrd"
        info = export_episode_to_rrd(
            traj_npz_path=npz_p,
            out_rrd_path=out_rrd,
            compiled_scene_dir=compiled_scene_dir,
            episode_meta=ep,
            flywheel_report=report,
            preview_png_path=prev_p,
            lift_png_path=lift_p,
            fps=fps,
            jpeg_quality=jpeg_quality,
            rr_module=rr,
        )
        exported_eps.append(info)
        valid_specs.append((ep, npz_p, prev_p, lift_p))

    combined_info: Optional[Dict[str, Any]] = None
    if valid_specs:
        combined_path = target_dir / "ai043_kitchen_flywheel_all_episodes.rrd"
        compiled, half_sizes = _load_compiled_scene(compiled_scene_dir)
        rr.init("RoboticX_G1_Kitchen_Flywheel_All", spawn=False)
        rr.save(str(combined_path))
        _log_static_scene(rr, compiled)

        frame_offset = 0
        combined_md_lines = [
            "# AI043_001 Kitchen Flywheel — All Clean Episodes",
            "",
            f"- **Clean Episodes Exported**: `{report.get('clean_episodes_exported', len(valid_specs))}` / `{report.get('episodes_total', len(valid_specs))}`",
            f"- **Total 25 Hz HDF5 Frames**: `{report.get('total_frames_exported', 0)}`",
            f"- **S1 Policy**: `{(report.get('s1_training_report') or {}).get('policy_family')}` (loss `-{(report.get('s1_training_report') or {}).get('loss_reduction_pct')}%`, hot reloaded: `{(report.get('s1_training_report') or {}).get('hot_reloaded')}`)",
            "",
            "## Episode Timeline",
        ]
        for ep, npz_p, prev_p, lift_p in valid_specs:
            with np.load(str(npz_p), allow_pickle=True) as raw:
                tr = {k: np.array(raw[k]) for k in raw.files}
            seg = _log_trajectory_segment(
                rr=rr,
                tr=tr,
                half_sizes=half_sizes,
                frame_offset=frame_offset,
                fps=float(fps),
                episode_id=str(ep["episode_id"]),
                jpeg_quality=int(jpeg_quality),
                preview_png_path=prev_p,
                lift_png_path=lift_p,
            )
            combined_md_lines.append(
                f"- `{ep['episode_id']}` (frames `{frame_offset}..{frame_offset + seg['frames'] - 1}`): "
                f"`{ep.get('object_id')}`, lift `{ep.get('pure_physics_lift_cm')} cm`, "
                f"`{ep.get('hand_contacts')}` contacts / `{ep.get('contact_force_n')} N`, s2=`{ep.get('s2_mode')}`"
            )
            frame_offset += seg["frames"]

        rr.log(
            "flywheel/episode_summary",
            rr.TextDocument("\n".join(combined_md_lines), media_type=rr.MediaType.MARKDOWN),
            static=True,
        )
        combined_info = {
            "rrd_path": str(combined_path),
            "episodes_included": len(valid_specs),
            "total_frames": frame_offset,
            "size_bytes": int(combined_path.stat().st_size if combined_path.exists() else 0),
        }

    manifest = {
        "run_dir": str(root),
        "out_dir": str(target_dir),
        "compiled_scene_dir": str(compiled_scene_dir) if compiled_scene_dir else None,
        "episode_rrds": exported_eps,
        "combined_rrd": combined_info,
    }
    manifest_path = target_dir / "rerun_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
