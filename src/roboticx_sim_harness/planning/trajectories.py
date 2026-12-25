"""Cartesian linear, articulated arc (SE(3) Rodrigues), and bimanual trajectory builders."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roboticx_sim_harness.core.g1_specs import LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES
from roboticx_sim_harness.core.schemas import Pose6D

_NAMED_AXES: Dict[str, np.ndarray] = {
    "+x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-x": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
}


def resolve_unit_axis(axis: object) -> np.ndarray:
    """Resolve a named axis ('+x', '-z', etc.) or 3-vector to a unit numpy vector."""
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key not in _NAMED_AXES:
            raise ValueError(f"Unsupported axis name {axis!r}; use +/-x, +/-y, +/-z or 3-vector.")
        return _NAMED_AXES[key].copy()
    vec = np.asarray(axis, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError(f"Axis vector must have shape (3,), got {vec.shape}.")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError("Axis vector must be non-zero.")
    return vec / norm


def _rodrigues_rotmat(axis_unit: np.ndarray, angle_rad: float) -> np.ndarray:
    ux, uy, uz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64
    )
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def generate_linear_cartesian_poses(
    start_pose: Pose6D,
    axis_vec: object,
    distance_m: float,
    step_size_m: float = 0.01,
) -> List[Pose6D]:
    """Generate evenly spaced Cartesian poses moving ``distance_m`` along ``axis_vec``."""
    u = resolve_unit_axis(axis_vec)
    step = max(0.002, abs(float(step_size_m)))
    num_steps = max(1, int(math.ceil(abs(float(distance_m)) / step)))
    T_start = start_pose.to_matrix()
    p0 = T_start[:3, 3]
    R0 = T_start[:3, :3]

    poses: List[Pose6D] = []
    for i in range(1, num_steps + 1):
        alpha = i / num_steps
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R0
        T[:3, 3] = p0 + u * (float(distance_m) * alpha)
        poses.append(Pose6D.from_matrix(T))
    return poses


def generate_arc_cartesian_poses(
    start_pose: Pose6D,
    pivot_pelvis: Sequence[float],
    axis_vec: object,
    angle_rad: float,
    num_steps: int = 16,
) -> List[Pose6D]:
    """Rotate ``start_pose`` around ``pivot_pelvis`` & ``axis_vec`` using SE(3) Rodrigues."""
    u = resolve_unit_axis(axis_vec)
    pivot = np.asarray(pivot_pelvis, dtype=np.float64)
    if pivot.shape != (3,):
        raise ValueError(f"pivot_pelvis must have length 3, got {pivot.shape}.")
    steps = max(2, int(num_steps))
    T0 = start_pose.to_matrix()
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]

    poses: List[Pose6D] = []
    for i in range(1, steps + 1):
        theta = float(angle_rad) * (i / steps)
        R_delta = _rodrigues_rotmat(u, theta)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_delta @ R0
        T[:3, 3] = pivot + R_delta @ (p0 - pivot)
        poses.append(Pose6D.from_matrix(T))
    return poses


def _resample_joint_waypoints(
    waypoints: Sequence[Mapping[str, float]],
    joint_names: Tuple[str, ...],
    target_len: int,
) -> List[Dict[str, float]]:
    if not waypoints:
        raise ValueError("Cannot resample empty waypoint list.")
    arr = np.array(
        [[float(wp[n]) for n in joint_names] for wp in waypoints], dtype=np.float64
    )
    if len(arr) == 1:
        return [{n: float(arr[0, i]) for i, n in enumerate(joint_names)} for _ in range(target_len)]
    src_t = np.linspace(0.0, 1.0, len(arr))
    dst_t = np.linspace(0.0, 1.0, target_len)
    out: List[Dict[str, float]] = []
    for t in dst_t:
        vals = [float(np.interp(t, src_t, arr[:, col])) for col in range(arr.shape[1])]
        out.append({n: vals[col] for col, n in enumerate(joint_names)})
    return out


def synchronize_bimanual_waypoints(
    left_wps: Sequence[Mapping[str, float]],
    right_wps: Sequence[Mapping[str, float]],
    base_q: Mapping[str, float],
    num_steps: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Resample both arms to phase-locked length and merge into upper-body joint dicts."""
    n = int(num_steps) if num_steps is not None else max(len(left_wps), len(right_wps), 8)
    n = max(1, n)
    left_sync = _resample_joint_waypoints(left_wps, LEFT_ARM_JOINT_NAMES, n)
    right_sync = _resample_joint_waypoints(right_wps, RIGHT_ARM_JOINT_NAMES, n)

    merged: List[Dict[str, float]] = []
    for l_wp, r_wp in zip(left_sync, right_sync):
        step = dict(base_q)
        step.update(l_wp)
        step.update(r_wp)
        merged.append(step)
    return merged
