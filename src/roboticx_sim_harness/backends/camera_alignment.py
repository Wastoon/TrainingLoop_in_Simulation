"""Dual-sim (MuJoCo MJCF <-> Isaac Lab USD) camera extrinsics & reprojection alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

import numpy as np

from roboticx_sim_harness.core.schemas import CameraExtrinsics

# OpenGL camera frame (-Z forward, +X right, +Y up) -> OpenCV optical frame (+Z forward, +X right, +Y down)
R_GL_TO_CV: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def quat_wxyz_to_rotmat(q: Iterable[float]) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        raise ValueError("Zero-norm quaternion provided.")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def extrinsics_to_link_T_cam_gl(cam: CameraExtrinsics) -> np.ndarray:
    """4x4 homogeneous transform T_{parent_link <- cam_opengl}."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rotmat(cam.quaternion_wxyz_opengl)
    T[:3, 3] = np.array(cam.position_xyz, dtype=np.float64)
    return T


def extrinsics_to_link_T_cam_cv(cam: CameraExtrinsics) -> np.ndarray:
    """4x4 homogeneous transform T_{parent_link <- cam_opencv}."""
    T_gl = extrinsics_to_link_T_cam_gl(cam)
    T_cv = np.eye(4, dtype=np.float64)
    T_cv[:3, :3] = T_gl[:3, :3] @ R_GL_TO_CV
    T_cv[:3, 3] = T_gl[:3, 3]
    return T_cv


def intrinsics_from_fov_y(fov_y_deg: float, width: int, height: int) -> Dict[str, float]:
    fy = (height / 2.0) / math.tan(math.radians(fov_y_deg) / 2.0)
    return {
        "fx": round(fy, 3),
        "fy": round(fy, 3),
        "cx": width / 2.0,
        "cy": height / 2.0,
    }


def load_camera_extrinsics(path: Union[str, Path]) -> List[CameraExtrinsics]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cams_raw = data.get("cameras", [])
    if not isinstance(cams_raw, list) or not cams_raw:
        raise ValueError(f"No cameras defined in {path}")
    return [CameraExtrinsics(**item) for item in cams_raw]


def project_point_cv(
    point_link_xyz: np.ndarray, cam: CameraExtrinsics
) -> Tuple[np.ndarray, float]:
    """Project a 3D point in ``parent_link`` frame into pixel coords (u, v) and depth Z."""
    T_link_cam_cv = extrinsics_to_link_T_cam_cv(cam)
    T_cam_link_cv = np.linalg.inv(T_link_cam_cv)
    p_h = np.array([point_link_xyz[0], point_link_xyz[1], point_link_xyz[2], 1.0])
    p_cam = T_cam_link_cv @ p_h
    z = float(p_cam[2])
    if z <= 1e-6:
        raise ValueError(f"Point behind camera {cam.name} (z={z:.4f}).")
    u = cam.fx * (float(p_cam[0]) / z) + cam.cx
    v = cam.fy * (float(p_cam[1]) / z) + cam.cy
    return np.array([u, v], dtype=np.float64), z


def unproject_pixel_cv(
    uv: np.ndarray, depth_m: float, cam: CameraExtrinsics
) -> np.ndarray:
    """Back-project pixel (u, v) + depth (m) back into ``parent_link`` 3D coordinates."""
    x_cam = (float(uv[0]) - cam.cx) * depth_m / cam.fx
    y_cam = (float(uv[1]) - cam.cy) * depth_m / cam.fy
    p_cam_h = np.array([x_cam, y_cam, depth_m, 1.0], dtype=np.float64)
    T_link_cam_cv = extrinsics_to_link_T_cam_cv(cam)
    return (T_link_cam_cv @ p_cam_h)[:3]


def compute_dual_sim_reprojection_error_cm(
    mjcf_cameras: Dict[str, CameraExtrinsics],
    usd_cameras: Dict[str, CameraExtrinsics],
    sample_depths_m: Tuple[float, ...] = (0.35, 0.60, 1.00),
) -> Dict[str, Any]:
    """Compare MuJoCo and USD camera extrinsics via 3D round-trip reprojection error (cm).

    For each camera and sample depth along the optical axis (plus off-axis points),
    projects a 3D point in ``mjcf_cam``, unprojects the same pixel at the same depth
    in ``usd_cam``, and measures the 3D Euclidean discrepancy in centimeters.
    """
    if set(mjcf_cameras.keys()) != set(usd_cameras.keys()):
        raise ValueError(
            f"Camera name mismatch: MJCF={sorted(mjcf_cameras)} USD={sorted(usd_cameras)}"
        )

    per_cam_max_cm: Dict[str, float] = {}
    overall_max_cm = 0.0
    local_offsets_cv = (
        np.array([0.0, 0.0, 1.0]),
        np.array([0.15, 0.10, 1.0]),
        np.array([-0.15, -0.10, 1.0]),
    )

    for name in sorted(mjcf_cameras.keys()):
        cam_mj = mjcf_cameras[name]
        cam_usd = usd_cameras[name]
        T_link_cam_mj = extrinsics_to_link_T_cam_cv(cam_mj)
        cam_max_cm = 0.0

        for depth in sample_depths_m:
            for ray in local_offsets_cv:
                p_cam_mj = ray * depth
                p_link = (T_link_cam_mj @ np.append(p_cam_mj, 1.0))[:3]
                uv, z_mj = project_point_cv(p_link, cam_mj)
                p_link_usd = unproject_pixel_cv(uv, z_mj, cam_usd)
                err_cm = float(np.linalg.norm(p_link - p_link_usd) * 100.0)
                if err_cm > cam_max_cm:
                    cam_max_cm = err_cm

        per_cam_max_cm[name] = round(cam_max_cm, 6)
        if cam_max_cm > overall_max_cm:
            overall_max_cm = cam_max_cm

    return {
        "per_camera_max_error_cm": per_cam_max_cm,
        "max_error_cm": round(overall_max_cm, 6),
        "threshold_cm": 1.5,
        "passed": overall_max_cm < 1.5,
    }
