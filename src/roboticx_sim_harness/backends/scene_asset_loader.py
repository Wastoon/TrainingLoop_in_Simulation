"""Decoupled PBR Visual (.glb) + Compact Rigid-Box / CoACD dual-engine scene asset loader.

Provides a single canonical ``SceneAssetBundle`` consumed by:
  - ``GenesisInteractiveSimEnv``: static PBR ``.glb`` (``fixed=True, collision=False,
    convexify=False``) + single compiled static-collision MJCF + dynamic ``.glb`` with CoACD.
  - ``MuJoCoDryRunSandbox`` & ``MuJoCoInteractiveSimEnv``: pure-collision merged MJCF
    (zero visual GLB overhead) + pelvis-frame ``PlanningScene`` / ESDF.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

import numpy as np
from pydantic import BaseModel, Field

from roboticx_sim_harness.backends.camera_alignment import quat_wxyz_to_rotmat
from roboticx_sim_harness.config import get_repo_root, load_yaml_file
from roboticx_sim_harness.core.schemas import Pose6D
from roboticx_sim_harness.perception.synthetic_rgbd import SyntheticObject
from roboticx_sim_harness.planning.voxel_planner import (
    BoxObstacle,
    ESDFGrid,
    PlanningScene,
)


def _expand_path(raw: Union[str, Path]) -> Path:
    return Path(os.path.expandvars(str(raw))).expanduser()


def _sanitize_xml_name(raw: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_")
    return cleaned or fallback


def _as_vec3(raw: Any, default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    if raw is None:
        return default
    if isinstance(raw, Mapping):
        if all(k in raw for k in ("x", "y", "z")):
            return (float(raw["x"]), float(raw["y"]), float(raw["z"]))
        return default
    arr = [float(v) for v in raw]
    if len(arr) >= 3:
        return (arr[0], arr[1], arr[2])
    if len(arr) == 1:
        return (arr[0], arr[0], arr[0])
    return default


def _normalize_quat_wxyz(q: Sequence[float]) -> Tuple[float, float, float, float]:
    arr = np.array([float(q[0]), float(q[1]), float(q[2]), float(q[3])], dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    arr /= n
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def euler_deg_to_quat_wxyz(
    euler_deg: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Convert intrinsic/extrinsic XYZ Euler angles in degrees to normalized (w, x, y, z)."""
    rx, ry, rz = (math.radians(float(v)) * 0.5 for v in euler_deg[:3])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return _normalize_quat_wxyz((w, x, y, z))


def quat_wxyz_to_euler_deg(
    quat_wxyz: Sequence[float],
) -> Tuple[float, float, float]:
    """Convert (w, x, y, z) quaternion to XYZ Euler angles in degrees."""
    w, x, y, z = _normalize_quat_wxyz(quat_wxyz)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def _quat_mul(
    q1: Sequence[float], q2: Sequence[float]
) -> Tuple[float, float, float, float]:
    w1, x1, y1, z1 = _normalize_quat_wxyz(q1)
    w2, x2, y2, z2 = _normalize_quat_wxyz(q2)
    return _normalize_quat_wxyz(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )
    )


def _extract_quat_wxyz(entry: Mapping[str, Any]) -> Tuple[float, float, float, float]:
    if "quat_wxyz" in entry and entry["quat_wxyz"] is not None:
        return _normalize_quat_wxyz(entry["quat_wxyz"])
    if "quat" in entry and entry["quat"] is not None:
        return _normalize_quat_wxyz(entry["quat"])
    if "quaternion" in entry and entry["quaternion"] is not None:
        q = entry["quaternion"]
        if isinstance(q, Mapping):
            return _normalize_quat_wxyz((q["w"], q["x"], q["y"], q["z"]))
        return _normalize_quat_wxyz(q)
    if "quat_xyzw" in entry and entry["quat_xyzw"] is not None:
        qx, qy, qz, qw = entry["quat_xyzw"]
        return _normalize_quat_wxyz((qw, qx, qy, qz))
    if "euler_deg" in entry and entry["euler_deg"] is not None:
        return euler_deg_to_quat_wxyz(entry["euler_deg"])
    if "euler_xyz_deg" in entry and entry["euler_xyz_deg"] is not None:
        return euler_deg_to_quat_wxyz(entry["euler_xyz_deg"])
    if "euler_rad" in entry and entry["euler_rad"] is not None:
        deg = [math.degrees(float(v)) for v in entry["euler_rad"][:3]]
        return euler_deg_to_quat_wxyz(deg)
    return (1.0, 0.0, 0.0, 0.0)


def _parse_friction(raw: Any) -> Tuple[float, float, float]:
    if raw is None:
        return (0.8, 0.005, 0.0001)
    if isinstance(raw, (int, float)):
        return (float(raw), 0.005, 0.0001)
    arr = [float(v) for v in raw]
    if len(arr) >= 3:
        return (arr[0], arr[1], arr[2])
    if len(arr) == 1:
        return (arr[0], 0.005, 0.0001)
    return (0.8, 0.005, 0.0001)


def _parse_color_rgb(raw: Any) -> Tuple[int, int, int]:
    if raw is None:
        return (180, 140, 100)
    arr = [float(v) for v in raw]
    if len(arr) < 3:
        return (180, 140, 100)
    if max(arr[:3]) <= 1.0:
        return (
            int(max(0, min(255, round(arr[0] * 255.0)))),
            int(max(0, min(255, round(arr[1] * 255.0)))),
            int(max(0, min(255, round(arr[2] * 255.0)))),
        )
    return (
        int(max(0, min(255, round(arr[0])))),
        int(max(0, min(255, round(arr[1])))),
        int(max(0, min(255, round(arr[2])))),
    )


def _world_to_pelvis_transform(
    robot_pelvis_world_xyz: Tuple[float, float, float],
    robot_pelvis_yaw_rad: float,
) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]:
    """Return (R_pelvis_from_world, q_pelvis_from_world_wxyz, p_pelvis_world)."""
    c = math.cos(-robot_pelvis_yaw_rad)
    s = math.sin(-robot_pelvis_yaw_rad)
    R_pw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q_pw = _normalize_quat_wxyz(
        (math.cos(-0.5 * robot_pelvis_yaw_rad), 0.0, 0.0, math.sin(-0.5 * robot_pelvis_yaw_rad))
    )
    p_w = np.asarray(robot_pelvis_world_xyz, dtype=np.float64)
    return R_pw, q_pw, p_w


def _yaw_quat_wxyz(yaw_rad: float) -> Tuple[float, float, float, float]:
    return _normalize_quat_wxyz((math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)))


class StaticCollisionBox(BaseModel):
    """Single tight static rigid-box collider in metric world coordinates (Z-up)."""

    model_config = {"arbitrary_types_allowed": True}

    name: str
    center_xyz: Tuple[float, float, float]
    half_extents_xyz: Tuple[float, float, float]
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    category: str = "static"
    is_support_surface: bool = False
    friction: Tuple[float, float, float] = (0.8, 0.005, 0.0001)


class DynamicObjectAsset(BaseModel):
    """Independent interactive object pairing a PBR visual .glb with collision geometry."""

    model_config = {"arbitrary_types_allowed": True}

    object_id: str
    label: str
    category: str = "manipulable"
    visual_glb: Optional[Path] = None
    collision_mesh: Optional[Path] = None
    collision_parts: List[Path] = Field(default_factory=list)
    pose_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    euler_xyz_deg: Optional[Tuple[float, float, float]] = None
    scale: float = 1.0
    bbox_size_xyz: Tuple[float, float, float] = (0.08, 0.08, 0.08)
    mass_kg: float = 0.3
    friction: Tuple[float, float, float] = (0.8, 0.005, 0.0001)
    convexify: bool = True
    coacd_threshold: float = 0.05
    semantic_aliases: List[str] = Field(default_factory=list)
    affordance_type: str = "grasp"
    color_rgb: Tuple[int, int, int] = (180, 140, 100)


class SceneAssetBundle(BaseModel):
    """Canonical dual-engine scene bundle (decoupled visual PBR + physics colliders)."""

    model_config = {"arbitrary_types_allowed": True}

    scene_id: str
    display_name: str = ""
    static_visual_glb: Optional[Path] = None
    static_visual_euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    static_visual_scale: float = 1.0
    hdri_path: Optional[Path] = None
    esdf_path: Optional[Path] = None
    robot_spawn_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.79)
    robot_spawn_yaw_rad: float = 0.0
    static_boxes: List[StaticCollisionBox] = Field(default_factory=list)
    dynamic_objects: List[DynamicObjectAsset] = Field(default_factory=list)
    source_manifest_path: Optional[Path] = None
    source_compiled_path: Optional[Path] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AlignmentReport(BaseModel):
    """Validation report for visual/collision asset integrity, scale, and spawn clearance."""

    passed: bool
    checks: Dict[str, bool] = Field(default_factory=dict)
    static_box_count: int = 0
    dynamic_object_count: int = 0
    missing_files: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    world_aabb_min_xyz: Optional[Tuple[float, float, float]] = None
    world_aabb_max_xyz: Optional[Tuple[float, float, float]] = None
    robot_spawn_clearance_m: float = 10.0


def _resolve_maybe_relative(base_dir: Path, raw_path: Any) -> Optional[Path]:
    if raw_path is None:
        return None
    s = str(raw_path).strip()
    if not s:
        return None
    p = _expand_path(s)
    if p.is_absolute():
        return p
    return base_dir / p


def _parse_box_entry(entry: Any, idx: int) -> Optional[StaticCollisionBox]:
    if not isinstance(entry, Mapping):
        return None
    name = str(
        entry.get("name")
        or entry.get("id")
        or entry.get("object_id")
        or entry.get("label")
        or f"box_{idx:04d}"
    )

    center: Optional[Tuple[float, float, float]] = None
    half_extents: Optional[Tuple[float, float, float]] = None
    quat = _extract_quat_wxyz(entry)

    if "bounds" in entry and isinstance(entry["bounds"], (list, tuple)) and len(entry["bounds"]) == 2:
        bmin = np.asarray(_as_vec3(entry["bounds"][0]), dtype=np.float64)
        bmax = np.asarray(_as_vec3(entry["bounds"][1]), dtype=np.float64)
        center = tuple(float(v) for v in 0.5 * (bmin + bmax))  # type: ignore[assignment]
        half_extents = tuple(float(v) for v in 0.5 * (bmax - bmin))  # type: ignore[assignment]
    elif ("min" in entry and "max" in entry) or ("aabb_min" in entry and "aabb_max" in entry):
        min_key = "min" if "min" in entry else "aabb_min"
        max_key = "max" if "max" in entry else "aabb_max"
        bmin = np.asarray(_as_vec3(entry[min_key]), dtype=np.float64)
        bmax = np.asarray(_as_vec3(entry[max_key]), dtype=np.float64)
        center = tuple(float(v) for v in 0.5 * (bmin + bmax))  # type: ignore[assignment]
        half_extents = tuple(float(v) for v in 0.5 * (bmax - bmin))  # type: ignore[assignment]
    else:
        for ckey in ("center_xyz", "center", "pos", "position"):
            if ckey in entry and entry[ckey] is not None:
                center = _as_vec3(entry[ckey])
                break
        for hkey in ("half_extents_xyz", "half_extents", "half_size", "half_sizes"):
            if hkey in entry and entry[hkey] is not None:
                half_extents = _as_vec3(entry[hkey])
                break
        if half_extents is None:
            for skey in ("extents", "dimensions", "full_size", "size"):
                if skey in entry and entry[skey] is not None:
                    raw_size = _as_vec3(entry[skey])
                    if bool(entry.get("size_is_half", False)):
                        half_extents = raw_size
                    else:
                        half_extents = (
                            0.5 * raw_size[0],
                            0.5 * raw_size[1],
                            0.5 * raw_size[2],
                        )
                    break

    if center is None or half_extents is None:
        return None

    return StaticCollisionBox(
        name=name,
        center_xyz=center,
        half_extents_xyz=half_extents,
        quat_wxyz=quat,
        category=str(entry.get("category") or entry.get("semantic") or "static"),
        is_support_surface=bool(
            entry.get("is_support_surface")
            or entry.get("support_surface")
            or entry.get("category") in ("counter", "table", "countertop", "desk", "shelf")
        ),
        friction=_parse_friction(entry.get("friction")),
    )


def _extract_raw_box_list(data: Any) -> List[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, Mapping):
        return []
    for key in (
        "boxes",
        "static_boxes",
        "colliders",
        "voxel_colliders",
        "rigid_boxes",
        "collision_boxes",
        "primitives",
        "obstacles",
    ):
        val = data.get(key)
        if isinstance(val, list):
            return val
        if isinstance(val, Mapping):
            return list(val.values())
    for parent_key in ("static", "collision", "physics", "scene"):
        parent = data.get(parent_key)
        if isinstance(parent, Mapping):
            nested = _extract_raw_box_list(parent)
            if nested:
                return nested
    return []


def _discover_object_meshes(base_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    search_dirs = [base_dir, base_dir / "objects", base_dir / "stl", base_dir / "meshes"]
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for ext in ("*.stl", "*.obj", "*.STL", "*.OBJ"):
            for mesh_path in sorted(sdir.glob(ext)):
                stem = mesh_path.stem
                if stem not in found:
                    found[stem] = mesh_path
    return found


def load_compiled_collision_boxes(
    compiled_path: Union[str, Path],
) -> Tuple[List[StaticCollisionBox], Dict[str, Any]]:
    """Load tight static rigid-box colliders and auxiliary metadata from compiled_scene.json."""
    path = _expand_path(compiled_path)
    if path.is_dir() or (not path.exists() and path.suffix.lower() != ".json"):
        base_dir = path
        json_path = path / "compiled_scene.json"
    else:
        base_dir = path.parent
        json_path = path

    meta: Dict[str, Any] = {
        "compiled_json_path": json_path if json_path.exists() else None,
        "compiled_dir": base_dir,
        "esdf_path": None,
        "esdf_meta": None,
        "object_stls": _discover_object_meshes(base_dir),
        "compiled_interactive_objects": {},
        "robot_spawn_xyz": None,
        "robot_spawn_yaw_rad": None,
        "raw_keys": [],
    }

    if not json_path.exists():
        # Still auto-discover ESDF if present in dir
        for cand in ("esdf.npz", "esdf_2d.npz", "esdf.npy"):
            if (base_dir / cand).exists():
                meta["esdf_path"] = base_dir / cand
                break
        return [], meta

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        meta["raw_keys"] = sorted(str(k) for k in raw.keys())
        for ekey in ("esdf_path", "esdf", "esdf_file"):
            esdf_val = raw.get(ekey)
            if esdf_val:
                if isinstance(esdf_val, Mapping):
                    meta["esdf_meta"] = dict(esdf_val)
                    file_entry = esdf_val.get("file") or esdf_val.get("path")
                    if file_entry:
                        meta["esdf_path"] = _resolve_maybe_relative(base_dir, file_entry)
                else:
                    meta["esdf_path"] = _resolve_maybe_relative(base_dir, esdf_val)
                break
        io_list = raw.get("interactive_objects")
        if isinstance(io_list, list):
            for io_item in io_list:
                if isinstance(io_item, Mapping) and io_item.get("id"):
                    meta["compiled_interactive_objects"][str(io_item["id"])] = dict(io_item)
        spawn = raw.get("robot_spawn") or raw.get("spawn_pose")
        if isinstance(spawn, Mapping):
            pos = spawn.get("pos") or spawn.get("position") or spawn.get("xyz")
            if pos is not None:
                meta["robot_spawn_xyz"] = _as_vec3(pos, (0.0, 0.0, 0.79))
            if "yaw_rad" in spawn:
                meta["robot_spawn_yaw_rad"] = float(spawn["yaw_rad"])
            elif "yaw_deg" in spawn:
                meta["robot_spawn_yaw_rad"] = math.radians(float(spawn["yaw_deg"]))
        elif isinstance(spawn, (list, tuple)) and len(spawn) >= 3:
            meta["robot_spawn_xyz"] = _as_vec3(spawn, (0.0, 0.0, 0.79))
        if raw.get("robot_spawn_xyz") is not None:
            meta["robot_spawn_xyz"] = _as_vec3(raw["robot_spawn_xyz"], (0.0, 0.0, 0.79))

    if meta["esdf_path"] is None:
        for cand in ("esdf.npz", "esdf_2d.npz", "esdf.npy"):
            if (base_dir / cand).exists():
                meta["esdf_path"] = base_dir / cand
                break

    boxes: List[StaticCollisionBox] = []
    for idx, entry in enumerate(_extract_raw_box_list(raw)):
        parsed = _parse_box_entry(entry, idx)
        if parsed is not None:
            boxes.append(parsed)
    return boxes, meta


def _parse_dynamic_object_entry(
    entry: Mapping[str, Any],
    base_dir: Path,
    default_obj_id: str,
) -> DynamicObjectAsset:
    obj_id = str(
        entry.get("object_id")
        or entry.get("id")
        or entry.get("name")
        or default_obj_id
    )
    label = str(entry.get("label") or entry.get("display_name") or obj_id.replace("_", " "))

    visual_raw = (
        entry.get("visual_glb")
        or entry.get("glb")
        or entry.get("glb_path")
        or entry.get("file")
        or entry.get("path")
        or entry.get("mesh_path")
    )
    visual_glb = _resolve_maybe_relative(base_dir, visual_raw)

    col_raw = entry.get("collision_mesh") or entry.get("collision_stl") or entry.get("stl")
    collision_mesh = _resolve_maybe_relative(base_dir, col_raw)

    col_parts_raw = entry.get("collision_parts") or entry.get("coacd_parts") or []
    collision_parts: List[Path] = []
    for p_raw in col_parts_raw:
        resolved = _resolve_maybe_relative(base_dir, p_raw)
        if resolved is not None:
            collision_parts.append(resolved)

    pose_raw = (
        entry.get("pose_xyz")
        or entry.get("pos")
        or entry.get("position")
        or entry.get("center_m")
        or entry.get("center")
        or entry.get("center_xyz")
    )
    pose_xyz = _as_vec3(pose_raw, (0.0, 0.0, 0.0))
    quat_wxyz = _extract_quat_wxyz(entry)

    euler_override: Optional[Tuple[float, float, float]] = None
    if entry.get("visual_euler_deg") is not None:
        euler_override = _as_vec3(entry["visual_euler_deg"], (0.0, 0.0, 0.0))
    elif str(entry.get("up_axis", "")).upper() == "Y":
        euler_override = (90.0, 0.0, 0.0)

    bbox_raw = entry.get("bbox_size_xyz") or entry.get("bbox_size") or entry.get("size") or entry.get("extents")
    if bbox_raw is None and isinstance(entry.get("bounds"), (list, tuple)) and len(entry["bounds"]) == 2:
        bmin = np.asarray(_as_vec3(entry["bounds"][0]), dtype=np.float64)
        bmax = np.asarray(_as_vec3(entry["bounds"][1]), dtype=np.float64)
        bbox_size = tuple(float(max(0.01, v)) for v in (bmax - bmin))
    else:
        bbox_size = _as_vec3(bbox_raw, (0.08, 0.08, 0.08))

    aliases_raw = entry.get("semantic_aliases") or entry.get("aliases") or []
    aliases = [str(a) for a in aliases_raw] if isinstance(aliases_raw, list) else [str(aliases_raw)]

    return DynamicObjectAsset(
        object_id=obj_id,
        label=label,
        category=str(entry.get("category") or "manipulable"),
        visual_glb=visual_glb,
        collision_mesh=collision_mesh,
        collision_parts=collision_parts,
        pose_xyz=pose_xyz,
        quat_wxyz=quat_wxyz,
        euler_xyz_deg=euler_override,
        scale=float(entry.get("scale", 1.0)),
        bbox_size_xyz=bbox_size,  # type: ignore[arg-type]
        mass_kg=float(entry.get("mass_kg", entry.get("mass", 0.3))),
        friction=_parse_friction(entry.get("friction")),
        convexify=bool(entry.get("convexify", True)),
        coacd_threshold=float(entry.get("coacd_threshold", 0.05)),
        semantic_aliases=aliases,
        affordance_type=str(entry.get("affordance_type") or "grasp"),
        color_rgb=_parse_color_rgb(entry.get("color_rgb") or entry.get("color")),
    )


def load_pbr_glb_manifest(manifest_path: Union[str, Path]) -> Dict[str, Any]:
    """Load decoupled PBR visual manifest (or auto-discover scene_static_pbr.glb + objects/*.glb)."""
    path = _expand_path(manifest_path)
    if path.is_dir() or (not path.exists() and path.suffix.lower() != ".json"):
        base_dir = path
        json_path = path / "pbr_glb_manifest.json"
    else:
        base_dir = path.parent
        json_path = path

    result: Dict[str, Any] = {
        "manifest_path": json_path if json_path.exists() else None,
        "pbr_dir": base_dir,
        "scene_id": None,
        "display_name": "",
        "static_visual_glb": None,
        "static_visual_euler_deg": (0.0, 0.0, 0.0),
        "static_visual_scale": 1.0,
        "hdri_path": None,
        "dynamic_objects": [],
    }

    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            if raw.get("scene_id"):
                result["scene_id"] = str(raw["scene_id"])
            if raw.get("display_name"):
                result["display_name"] = str(raw["display_name"])
            for key in ("static_glb", "scene_static_glb", "static_mesh", "static_pbr_glb", "static_visual_glb"):
                if raw.get(key):
                    result["static_visual_glb"] = _resolve_maybe_relative(base_dir, raw[key])
                    break
            if raw.get("static_visual_euler_deg") is not None:
                result["static_visual_euler_deg"] = _as_vec3(raw["static_visual_euler_deg"], (0.0, 0.0, 0.0))
            elif raw.get("euler_deg") is not None:
                result["static_visual_euler_deg"] = _as_vec3(raw["euler_deg"], (0.0, 0.0, 0.0))
            elif str(raw.get("up_axis", "")).upper() == "Y":
                result["static_visual_euler_deg"] = (90.0, 0.0, 0.0)
            if raw.get("scale") is not None:
                result["static_visual_scale"] = float(raw["scale"])
            elif raw.get("static_visual_scale") is not None:
                result["static_visual_scale"] = float(raw["static_visual_scale"])
            for hkey in ("hdri_path", "hdri", "env_map"):
                if raw.get(hkey):
                    result["hdri_path"] = _resolve_maybe_relative(base_dir, raw[hkey])
                    break

            objs_raw: Any = None
            for okey in ("objects", "dynamic_objects", "items", "interactive_objects"):
                if okey in raw and raw[okey] is not None:
                    objs_raw = raw[okey]
                    break
            dyn_objs: List[DynamicObjectAsset] = []
            if isinstance(objs_raw, list):
                for idx, entry in enumerate(objs_raw):
                    if isinstance(entry, Mapping):
                        dyn_objs.append(_parse_dynamic_object_entry(entry, base_dir, f"obj_{idx:03d}"))
            elif isinstance(objs_raw, Mapping):
                for key, entry in objs_raw.items():
                    if isinstance(entry, Mapping):
                        dyn_objs.append(_parse_dynamic_object_entry(entry, base_dir, str(key)))
                    elif isinstance(entry, str):
                        dyn_objs.append(
                            DynamicObjectAsset(
                                object_id=str(key),
                                label=str(key).replace("_", " "),
                                visual_glb=_resolve_maybe_relative(base_dir, entry),
                            )
                        )
            result["dynamic_objects"] = dyn_objs

    # Fallback discovery when manifest omits files or doesn't exist
    if result["static_visual_glb"] is None:
        default_static = base_dir / "scene_static_pbr.glb"
        result["static_visual_glb"] = default_static
    if result["hdri_path"] is None and base_dir.is_dir():
        hdr_files = sorted(base_dir.glob("*.hdr"))
        if hdr_files:
            result["hdri_path"] = hdr_files[0]
    if not result["dynamic_objects"] and (base_dir / "objects").is_dir():
        for glb in sorted((base_dir / "objects").glob("*.glb")):
            result["dynamic_objects"].append(
                DynamicObjectAsset(
                    object_id=glb.stem,
                    label=glb.stem.replace("_", " "),
                    visual_glb=glb,
                )
            )
    return result


def load_scene_asset_bundle(
    pbr_glb_dir: Optional[Union[str, Path]] = None,
    compiled_scene_dir: Optional[Union[str, Path]] = None,
    scene_id: Optional[str] = None,
    display_name: str = "",
    static_visual_euler_deg: Optional[Sequence[float]] = None,
    hdri_path: Optional[Union[str, Path]] = None,
    esdf_path: Optional[Union[str, Path]] = None,
    robot_spawn_xyz: Optional[Sequence[float]] = None,
    robot_spawn_yaw_rad: Optional[float] = None,
    allow_missing_files: bool = True,
) -> SceneAssetBundle:
    """Merge a decoupled PBR visual directory and compiled collision directory into one bundle."""
    pbr_meta: Dict[str, Any] = {}
    if pbr_glb_dir is not None:
        pbr_meta = load_pbr_glb_manifest(pbr_glb_dir)

    static_boxes: List[StaticCollisionBox] = []
    comp_meta: Dict[str, Any] = {}
    if compiled_scene_dir is not None:
        static_boxes, comp_meta = load_compiled_collision_boxes(compiled_scene_dir)

    # Match standalone STL/OBJ collision meshes & compiled metadata to dynamic objects
    dyn_objects: List[DynamicObjectAsset] = list(pbr_meta.get("dynamic_objects", []))
    object_stls: Dict[str, Path] = comp_meta.get("object_stls", {})
    compiled_io: Dict[str, Dict[str, Any]] = comp_meta.get("compiled_interactive_objects", {})
    for obj in dyn_objects:
        if obj.collision_mesh is None:
            for candidate_key in (obj.object_id, obj.visual_glb.stem if obj.visual_glb else ""):
                if candidate_key and candidate_key in object_stls:
                    obj.collision_mesh = object_stls[candidate_key]
                    break
        io_meta = compiled_io.get(obj.object_id)
        if io_meta:
            if io_meta.get("category") and obj.category == "manipulable":
                obj.category = str(io_meta["category"])
            if io_meta.get("size_m") and obj.bbox_size_xyz == (0.08, 0.08, 0.08):
                obj.bbox_size_xyz = _as_vec3(io_meta["size_m"], obj.bbox_size_xyz)
            if io_meta.get("center") and obj.pose_xyz == (0.0, 0.0, 0.0):
                obj.pose_xyz = _as_vec3(io_meta["center"], obj.pose_xyz)

    resolved_scene_id = (
        scene_id
        or pbr_meta.get("scene_id")
        or (_expand_path(pbr_glb_dir).name if pbr_glb_dir else None)
        or (_expand_path(compiled_scene_dir).name if compiled_scene_dir else None)
        or "unnamed_scene"
    )
    resolved_euler = (
        _as_vec3(static_visual_euler_deg, (0.0, 0.0, 0.0))
        if static_visual_euler_deg is not None
        else pbr_meta.get("static_visual_euler_deg", (0.0, 0.0, 0.0))
    )
    resolved_hdri = _expand_path(hdri_path) if hdri_path else pbr_meta.get("hdri_path")
    resolved_esdf = _expand_path(esdf_path) if esdf_path else comp_meta.get("esdf_path")
    resolved_spawn_xyz = (
        _as_vec3(robot_spawn_xyz, (0.0, 0.0, 0.79))
        if robot_spawn_xyz is not None
        else (comp_meta.get("robot_spawn_xyz") or (0.0, 0.0, 0.79))
    )
    resolved_spawn_yaw = (
        float(robot_spawn_yaw_rad)
        if robot_spawn_yaw_rad is not None
        else float(comp_meta.get("robot_spawn_yaw_rad") or 0.0)
    )

    bundle = SceneAssetBundle(
        scene_id=resolved_scene_id,
        display_name=display_name or str(pbr_meta.get("display_name") or resolved_scene_id),
        static_visual_glb=pbr_meta.get("static_visual_glb"),
        static_visual_euler_deg=resolved_euler,
        static_visual_scale=float(pbr_meta.get("static_visual_scale", 1.0)),
        hdri_path=resolved_hdri,
        esdf_path=resolved_esdf,
        robot_spawn_xyz=resolved_spawn_xyz,
        robot_spawn_yaw_rad=resolved_spawn_yaw,
        static_boxes=static_boxes,
        dynamic_objects=dyn_objects,
        source_manifest_path=pbr_meta.get("manifest_path"),
        source_compiled_path=comp_meta.get("compiled_json_path"),
        metadata={
            "pbr_dir": str(pbr_meta["pbr_dir"]) if pbr_meta.get("pbr_dir") else None,
            "compiled_dir": str(comp_meta["compiled_dir"]) if comp_meta.get("compiled_dir") else None,
            "compiled_raw_keys": comp_meta.get("raw_keys", []),
            "discovered_object_stls": {k: str(v) for k, v in object_stls.items()},
        },
    )

    if not allow_missing_files:
        report = validate_visual_collision_alignment(bundle, require_files_exist=True)
        if not report.passed:
            raise FileNotFoundError(
                f"SceneAssetBundle '{bundle.scene_id}' failed strict validation: {report.errors}"
            )
    return bundle


def load_scene_config(
    scene_spec: Union[str, Path],
    repo_root: Optional[Path] = None,
    allow_missing_files: bool = True,
) -> SceneAssetBundle:
    """Load a ``SceneAssetBundle`` from a preset name (e.g. ``ai043_kitchen``) or YAML path."""
    root = repo_root if repo_root is not None else get_repo_root()
    spec_path = _expand_path(scene_spec)
    if spec_path.exists():
        cfg_path = spec_path
    else:
        name = str(scene_spec)
        if not name.endswith((".yaml", ".yml")):
            name = f"{name}.yaml"
        cfg_path = root / "configs" / "scenes" / name
    if not cfg_path.exists():
        raise FileNotFoundError(f"Scene config not found: {cfg_path}")

    cfg = load_yaml_file(cfg_path)

    def _with_env(key: str, env_key: str) -> Optional[str]:
        env_name = cfg.get(env_key)
        if env_name and os.environ.get(str(env_name)):
            return os.environ[str(env_name)]
        val = cfg.get(key)
        return str(val) if val else None

    pbr_dir = _with_env("pbr_glb_dir", "pbr_glb_dir_env")
    compiled_dir = _with_env("compiled_scene_dir", "compiled_scene_dir_env")
    hdri_path = _with_env("hdri_path", "hdri_path_env")
    esdf_path = _with_env("esdf_path", "esdf_path_env")

    bundle = load_scene_asset_bundle(
        pbr_glb_dir=pbr_dir,
        compiled_scene_dir=compiled_dir,
        scene_id=str(cfg["scene_id"]) if cfg.get("scene_id") else None,
        display_name=str(cfg.get("display_name") or ""),
        static_visual_euler_deg=cfg.get("static_visual_euler_deg"),
        hdri_path=hdri_path,
        esdf_path=esdf_path,
        robot_spawn_xyz=cfg.get("robot_spawn_xyz"),
        robot_spawn_yaw_rad=cfg.get("robot_spawn_yaw_rad"),
        allow_missing_files=allow_missing_files,
    )
    bundle.metadata["scene_config_path"] = str(cfg_path)
    bundle.metadata["use_static_collision_boxes"] = bool(cfg.get("use_static_collision_boxes", True))
    bundle.metadata["use_coacd_for_dynamic"] = bool(cfg.get("use_coacd_for_dynamic", True))
    return bundle


def _fmt_vec(vals: Sequence[float], digits: int = 6) -> str:
    return " ".join(f"{float(v):.{digits}f}" for v in vals)


def _append_static_boxes_body(
    worldbody: ET.Element,
    boxes: Sequence[StaticCollisionBox],
    body_name: str = "scene_static_colliders",
) -> ET.Element:
    body = ET.SubElement(worldbody, "body", {"name": body_name, "pos": "0 0 0"})
    for idx, box in enumerate(boxes):
        geom_name = f"scene_static_box_{idx:04d}_{_sanitize_xml_name(box.name, 'box')}"
        hx = max(1e-4, float(box.half_extents_xyz[0]))
        hy = max(1e-4, float(box.half_extents_xyz[1]))
        hz = max(1e-4, float(box.half_extents_xyz[2]))
        ET.SubElement(
            body,
            "geom",
            {
                "name": geom_name,
                "type": "box",
                "pos": _fmt_vec(box.center_xyz),
                "quat": _fmt_vec(_normalize_quat_wxyz(box.quat_wxyz)),
                "size": _fmt_vec((hx, hy, hz)),
                "contype": "1",
                "conaffinity": "1",
                "friction": _fmt_vec(box.friction, digits=5),
                "rgba": "0.20 0.85 0.35 0.35",
            },
        )
    return body


def compile_static_collision_mjcf(
    bundle: SceneAssetBundle,
    output_path: Optional[Union[str, Path]] = None,
    include_floor: bool = False,
) -> str:
    """Compile all static rigid-box colliders into a single pure-collision MJCF entity.

    No ``<freejoint>`` is placed on ``scene_static_colliders`` so both MuJoCo and Genesis
    treat the entire set of boxes as a single static world entity.
    """
    mj = ET.Element("mujoco", {"model": f"{_sanitize_xml_name(bundle.scene_id)}_static_colliders"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    worldbody = ET.SubElement(mj, "worldbody")
    if include_floor:
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "scene_floor",
                "type": "plane",
                "size": "15 15 0.1",
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.75 0.75 0.78 1",
            },
        )
    _append_static_boxes_body(worldbody, bundle.static_boxes)

    ET.indent(mj, space="  ")
    xml_text = ET.tostring(mj, encoding="unicode") + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml_text, encoding="utf-8")
    return xml_text


def compile_merged_mujoco_scene_mjcf(
    robot_mjcf_path: Union[str, Path],
    bundle: SceneAssetBundle,
    output_path: Optional[Union[str, Path]] = None,
    include_dynamic_objects: bool = True,
    dynamic_object_poses: Optional[Mapping[str, Tuple[Sequence[float], Sequence[float]]]] = None,
) -> str:
    """Merge the robot MJCF with static rigid-box colliders and dynamic object proxies."""
    robot_path = Path(robot_mjcf_path)
    tree = ET.parse(str(robot_path))
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    # Place robot pelvis at bundle spawn pose
    for body in worldbody.findall("body"):
        if body.get("name") == "pelvis":
            body.set("pos", _fmt_vec(bundle.robot_spawn_xyz))
            body.set("quat", _fmt_vec(_yaw_quat_wxyz(bundle.robot_spawn_yaw_rad)))
            break

    # Inject single static collision body (no freejoint)
    _append_static_boxes_body(worldbody, bundle.static_boxes)

    if include_dynamic_objects and bundle.dynamic_objects:
        asset_elem = root.find("asset")
        if asset_elem is None:
            asset_elem = ET.Element("asset")
            root.insert(0, asset_elem)

        for idx, obj in enumerate(bundle.dynamic_objects):
            sanitized = _sanitize_xml_name(obj.object_id, f"obj_{idx:03d}")
            body_name = f"scene_dyn_{sanitized}"
            pos = obj.pose_xyz
            quat = obj.quat_wxyz
            if dynamic_object_poses and obj.object_id in dynamic_object_poses:
                p_override, q_override = dynamic_object_poses[obj.object_id]
                pos = _as_vec3(p_override, pos)
                quat = _normalize_quat_wxyz(q_override)

            dyn_body = ET.SubElement(
                worldbody,
                "body",
                {
                    "name": body_name,
                    "pos": _fmt_vec(pos),
                    "quat": _fmt_vec(_normalize_quat_wxyz(quat)),
                },
            )
            ET.SubElement(dyn_body, "freejoint", {"name": f"{body_name}_freejoint"})

            # Prefer precomputed CoACD parts -> standalone collision STL/OBJ -> tight box proxy
            existing_parts = [p for p in obj.collision_parts if p.exists()]
            if existing_parts:
                part_mass = max(0.01, float(obj.mass_kg) / float(len(existing_parts)))
                for p_idx, part_path in enumerate(existing_parts):
                    mesh_name = f"{body_name}_part_{p_idx:03d}"
                    ET.SubElement(
                        asset_elem,
                        "mesh",
                        {
                            "name": mesh_name,
                            "file": str(part_path.resolve()),
                            "scale": _fmt_vec((obj.scale, obj.scale, obj.scale)),
                        },
                    )
                    ET.SubElement(
                        dyn_body,
                        "geom",
                        {
                            "name": f"{body_name}_col_{p_idx:03d}",
                            "type": "mesh",
                            "mesh": mesh_name,
                            "mass": f"{part_mass:.4f}",
                            "contype": "1",
                            "conaffinity": "1",
                            "friction": _fmt_vec(obj.friction, digits=5),
                        },
                    )
            elif obj.collision_mesh is not None and obj.collision_mesh.exists():
                mesh_name = f"{body_name}_mesh"
                ET.SubElement(
                    asset_elem,
                    "mesh",
                    {
                        "name": mesh_name,
                        "file": str(obj.collision_mesh.resolve()),
                        "scale": _fmt_vec((obj.scale, obj.scale, obj.scale)),
                    },
                )
                ET.SubElement(
                    dyn_body,
                    "geom",
                    {
                        "name": f"{body_name}_col_mesh",
                        "type": "mesh",
                        "mesh": mesh_name,
                        "mass": f"{max(0.01, float(obj.mass_kg)):.4f}",
                        "contype": "1",
                        "conaffinity": "1",
                        "friction": _fmt_vec(obj.friction, digits=5),
                    },
                )
            else:
                hx = max(0.005, 0.5 * float(obj.bbox_size_xyz[0]) * float(obj.scale))
                hy = max(0.005, 0.5 * float(obj.bbox_size_xyz[1]) * float(obj.scale))
                hz = max(0.005, 0.5 * float(obj.bbox_size_xyz[2]) * float(obj.scale))
                rgba = f"{obj.color_rgb[0] / 255.0:.3f} {obj.color_rgb[1] / 255.0:.3f} {obj.color_rgb[2] / 255.0:.3f} 1"
                ET.SubElement(
                    dyn_body,
                    "geom",
                    {
                        "name": f"{body_name}_box",
                        "type": "box",
                        "size": _fmt_vec((hx, hy, hz)),
                        "mass": f"{max(0.01, float(obj.mass_kg)):.4f}",
                        "contype": "1",
                        "conaffinity": "1",
                        "friction": _fmt_vec(obj.friction, digits=5),
                        "rgba": rgba,
                    },
                )

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode") + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml_text, encoding="utf-8")
    return xml_text


def bundle_to_planning_scene(
    bundle: SceneAssetBundle,
    robot_pelvis_world_xyz: Optional[Tuple[float, float, float]] = None,
    robot_pelvis_yaw_rad: Optional[float] = None,
    max_distance_m: float = 2.5,
    include_dynamic_objects: bool = False,
    dynamic_object_poses: Optional[Mapping[str, Tuple[Sequence[float], Sequence[float]]]] = None,
    clearance_margin_m: float = 0.025,
) -> PlanningScene:
    """Transform bundle colliders (and optional ESDF) from world frame into G1 pelvis frame."""
    pelvis_xyz = robot_pelvis_world_xyz if robot_pelvis_world_xyz is not None else bundle.robot_spawn_xyz
    pelvis_yaw = robot_pelvis_yaw_rad if robot_pelvis_yaw_rad is not None else bundle.robot_spawn_yaw_rad
    R_pw, q_pw, p_w = _world_to_pelvis_transform(pelvis_xyz, pelvis_yaw)

    obstacles: List[BoxObstacle] = []
    for box in bundle.static_boxes:
        c_p = R_pw @ (np.asarray(box.center_xyz, dtype=np.float64) - p_w)
        r_bound = float(np.linalg.norm(np.asarray(box.half_extents_xyz, dtype=np.float64)))
        if float(np.linalg.norm(c_p)) - r_bound > max_distance_m:
            continue
        q_p = _quat_mul(q_pw, box.quat_wxyz)
        obstacles.append(
            BoxObstacle(
                name=box.name,
                center_xyz=(float(c_p[0]), float(c_p[1]), float(c_p[2])),
                half_extents_xyz=box.half_extents_xyz,
                quat_wxyz=q_p,
            )
        )

    if include_dynamic_objects:
        for obj in bundle.dynamic_objects:
            pos = obj.pose_xyz
            quat = obj.quat_wxyz
            if dynamic_object_poses and obj.object_id in dynamic_object_poses:
                p_o, q_o = dynamic_object_poses[obj.object_id]
                pos = _as_vec3(p_o, pos)
                quat = _normalize_quat_wxyz(q_o)
            c_p = R_pw @ (np.asarray(pos, dtype=np.float64) - p_w)
            hx = 0.5 * float(obj.bbox_size_xyz[0]) * float(obj.scale)
            hy = 0.5 * float(obj.bbox_size_xyz[1]) * float(obj.scale)
            hz = 0.5 * float(obj.bbox_size_xyz[2]) * float(obj.scale)
            r_bound = math.sqrt(hx * hx + hy * hy + hz * hz)
            if float(np.linalg.norm(c_p)) - r_bound > max_distance_m:
                continue
            q_p = _quat_mul(q_pw, quat)
            obstacles.append(
                BoxObstacle(
                    name=f"dyn_{obj.object_id}",
                    center_xyz=(float(c_p[0]), float(c_p[1]), float(c_p[2])),
                    half_extents_xyz=(hx, hy, hz),
                    quat_wxyz=q_p,
                )
            )

    esdf_grid: Optional[ESDFGrid] = None
    if bundle.esdf_path is not None and bundle.esdf_path.exists() and bundle.esdf_path.suffix == ".npz":
        try:
            esdf_grid = ESDFGrid.from_npz(bundle.esdf_path)
            T_world_from_pelvis = np.eye(4, dtype=np.float64)
            T_world_from_pelvis[:3, :3] = R_pw.T
            T_world_from_pelvis[:3, 3] = p_w
            esdf_grid.T_grid_from_query = T_world_from_pelvis
        except Exception:
            esdf_grid = None

    return PlanningScene(
        boxes=obstacles,
        esdf=esdf_grid,
        clearance_margin_m=clearance_margin_m,
    )


def bundle_to_synthetic_objects(bundle: SceneAssetBundle) -> List[SyntheticObject]:
    """Convert bundle dynamic objects into pelvis-frame ``SyntheticObject`` proxies."""
    R_pw, q_pw, p_w = _world_to_pelvis_transform(bundle.robot_spawn_xyz, bundle.robot_spawn_yaw_rad)
    syn_objs: List[SyntheticObject] = []
    for obj in bundle.dynamic_objects:
        pos_p = R_pw @ (np.asarray(obj.pose_xyz, dtype=np.float64) - p_w)
        r_obj = quat_wxyz_to_rotmat(_quat_mul(q_pw, obj.quat_wxyz))
        T_p = np.eye(4, dtype=np.float64)
        T_p[:3, :3] = r_obj
        T_p[:3, 3] = pos_p
        pose_p = Pose6D.from_matrix(T_p)
        size_xyz = (
            max(0.01, float(obj.bbox_size_xyz[0]) * float(obj.scale)),
            max(0.01, float(obj.bbox_size_xyz[1]) * float(obj.scale)),
            max(0.01, float(obj.bbox_size_xyz[2]) * float(obj.scale)),
        )
        syn_objs.append(
            SyntheticObject(
                object_id=obj.object_id,
                label=obj.label,
                category=obj.category,
                pose_pelvis=pose_p,
                size_xyz_m=size_xyz,
                shape="box",
                color_rgb=obj.color_rgb,
                affordance_type=obj.affordance_type,
            )
        )
    return syn_objs


def validate_visual_collision_alignment(
    bundle: SceneAssetBundle,
    require_files_exist: bool = False,
    min_robot_clearance_m: float = 0.05,
) -> AlignmentReport:
    """Validate asset file presence, metric scale sanity, AABB bounds, and spawn clearance."""
    missing_files: List[str] = []
    warnings: List[str] = []
    errors: List[str] = []
    checks: Dict[str, bool] = {}

    def _check_file(label: str, path: Optional[Path], required: bool = False) -> bool:
        if path is None:
            if required:
                warnings.append(f"{label} path is not configured.")
            return True
        if not path.exists():
            missing_files.append(f"{label}: {path}")
            if require_files_exist:
                errors.append(f"Missing {label}: {path}")
                return False
            warnings.append(f"Missing {label} (allowed offline): {path}")
        return True

    files_ok = True
    files_ok = _check_file("static_visual_glb", bundle.static_visual_glb, required=True) and files_ok
    files_ok = _check_file("hdri_path", bundle.hdri_path) and files_ok
    files_ok = _check_file("esdf_path", bundle.esdf_path) and files_ok
    for obj in bundle.dynamic_objects:
        files_ok = _check_file(f"object[{obj.object_id}].visual_glb", obj.visual_glb) and files_ok
        files_ok = _check_file(f"object[{obj.object_id}].collision_mesh", obj.collision_mesh) and files_ok
        for p_idx, part in enumerate(obj.collision_parts):
            files_ok = _check_file(f"object[{obj.object_id}].part[{p_idx}]", part) and files_ok
    checks["files_exist"] = files_ok

    # Box extent positivity, finiteness, and metric scale sanity
    extents_ok = True
    scale_ok = True
    aabb_min: Optional[np.ndarray] = None
    aabb_max: Optional[np.ndarray] = None
    spawn_pt = np.asarray(bundle.robot_spawn_xyz, dtype=np.float64)
    min_spawn_clearance = 10.0

    for box in bundle.static_boxes:
        c = np.asarray(box.center_xyz, dtype=np.float64)
        h = np.asarray(box.half_extents_xyz, dtype=np.float64)
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h))):
            errors.append(f"Static box '{box.name}' contains non-finite coordinates or extents.")
            extents_ok = False
            continue
        if np.any(h <= 0.0):
            errors.append(f"Static box '{box.name}' has non-positive half_extents {box.half_extents_xyz}.")
            extents_ok = False
            continue
        max_full_extent = float(np.max(h) * 2.0)
        if max_full_extent < 0.001 or max_full_extent > 50.0:
            errors.append(
                f"Static box '{box.name}' max extent {max_full_extent:.4f} m outside metric range [0.001, 50.0] m."
            )
            scale_ok = False

        # Compute conservative world AABB for oriented box
        R = quat_wxyz_to_rotmat(box.quat_wxyz)
        world_h = np.abs(R) @ h
        b_min = c - world_h
        b_max = c + world_h
        aabb_min = b_min if aabb_min is None else np.minimum(aabb_min, b_min)
        aabb_max = b_max if aabb_max is None else np.maximum(aabb_max, b_max)

        obs = BoxObstacle(
            name=box.name,
            center_xyz=box.center_xyz,
            half_extents_xyz=box.half_extents_xyz,
            quat_wxyz=box.quat_wxyz,
        )
        d = obs.distance_to_point(spawn_pt)
        if d < min_spawn_clearance:
            min_spawn_clearance = d

    checks["box_extents_valid"] = extents_ok
    checks["metric_scale_sane"] = scale_ok

    spawn_ok = min_spawn_clearance >= min_robot_clearance_m or not bundle.static_boxes
    if not spawn_ok:
        errors.append(
            f"Robot spawn {bundle.robot_spawn_xyz} clearance {min_spawn_clearance:.3f} m "
            f"< required {min_robot_clearance_m:.3f} m."
        )
    checks["robot_spawn_clear"] = spawn_ok

    # Dynamic object sanity checks
    dyn_ok = True
    for obj in bundle.dynamic_objects:
        if obj.mass_kg <= 0.0 or not math.isfinite(obj.mass_kg):
            errors.append(f"Dynamic object '{obj.object_id}' has invalid mass_kg={obj.mass_kg}.")
            dyn_ok = False
        if any(float(s) <= 0.0 for s in obj.bbox_size_xyz):
            errors.append(f"Dynamic object '{obj.object_id}' has non-positive bbox_size_xyz={obj.bbox_size_xyz}.")
            dyn_ok = False
        if obj.euler_xyz_deg is not None and any(abs(v) > 0.01 for v in obj.euler_xyz_deg):
            warnings.append(
                f"Dynamic object '{obj.object_id}' applies visual axis rotation euler_xyz_deg={obj.euler_xyz_deg}."
            )
    checks["dynamic_objects_valid"] = dyn_ok

    if not bundle.static_boxes:
        warnings.append("Bundle has 0 static collision boxes.")

    passed = all(checks.values()) and not errors
    return AlignmentReport(
        passed=passed,
        checks=checks,
        static_box_count=len(bundle.static_boxes),
        dynamic_object_count=len(bundle.dynamic_objects),
        missing_files=missing_files,
        warnings=warnings,
        errors=errors,
        world_aabb_min_xyz=tuple(float(v) for v in aabb_min) if aabb_min is not None else None,  # type: ignore[arg-type]
        world_aabb_max_xyz=tuple(float(v) for v in aabb_max) if aabb_max is not None else None,  # type: ignore[arg-type]
        robot_spawn_clearance_m=round(float(min_spawn_clearance), 4),
    )
