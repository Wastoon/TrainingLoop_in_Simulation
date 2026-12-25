"""Fast pure-NumPy pinhole Z-buffer RGB-D renderer for Phase 2 local verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from roboticx_sim_harness.backends.camera_alignment import (
    extrinsics_to_link_T_cam_cv,
    load_camera_extrinsics,
)
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.g1_specs import (
    compute_arm_fk_pelvis,
    compute_torso_transform_pelvis,
)
from roboticx_sim_harness.core.schemas import CameraExtrinsics, Pose6D
from roboticx_sim_harness.perception.rgbd_types import RGBDFrame


@dataclass
class SyntheticObject:
    """3D object primitive rendered into the pinhole Z-buffer camera scene."""

    object_id: str
    label: str
    category: str
    pose_pelvis: Pose6D
    size_xyz_m: Tuple[float, float, float] = (0.08, 0.08, 0.12)
    shape: str = "box"  # "box" | "cylinder" | "sphere"
    color_rgb: Tuple[int, int, int] = (180, 120, 80)
    affordance_type: str = "grasp"
    hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None
    hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None
    is_occluder: bool = False
    _cached_surface_pts_local: Optional[np.ndarray] = field(
        default=None, init=False, repr=False
    )

    def sample_surface_points_pelvis(self, step_m: float = 0.008) -> np.ndarray:
        """Return dense surface point samples (N, 3) in pelvis frame."""
        if self._cached_surface_pts_local is None:
            sx, sy, sz = (
                float(self.size_xyz_m[0]),
                float(self.size_xyz_m[1]),
                float(self.size_xyz_m[2]),
            )
            hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
            pts_list: List[np.ndarray] = []
            if self.shape == "sphere":
                rx, ry, rz = hx, hy, hz
                n_theta = max(12, int(np.ceil(np.pi * max(rx, ry, rz) / step_m)))
                n_phi = max(20, int(np.ceil(2.0 * np.pi * max(rx, ry) / step_m)))
                thetas = np.linspace(0.05, np.pi - 0.05, n_theta)
                phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
                tt, pp = np.meshgrid(thetas, phis, indexing="ij")
                xs = rx * np.sin(tt) * np.cos(pp)
                ys = ry * np.sin(tt) * np.sin(pp)
                zs = rz * np.cos(tt)
                local = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
            elif self.shape == "cylinder":
                rx, ry = hx, hy
                n_phi = max(24, int(np.ceil(2.0 * np.pi * max(rx, ry) / step_m)))
                n_z = max(8, int(np.ceil(sz / step_m)))
                phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
                zs = np.linspace(-hz, hz, n_z)
                pp, zz = np.meshgrid(phis, zs, indexing="ij")
                xs = rx * np.cos(pp)
                ys = ry * np.sin(pp)
                pts_list.append(np.stack([xs.ravel(), ys.ravel(), zz.ravel()], axis=1))
                # Top & bottom caps
                n_r = max(4, int(np.ceil(max(rx, ry) / step_m)))
                rs = np.linspace(0.0, 1.0, n_r)
                rr, p2 = np.meshgrid(rs, phis, indexing="ij")
                cx = rx * rr * np.cos(p2)
                cy = ry * rr * np.sin(p2)
                pts_list.append(
                    np.stack([cx.ravel(), cy.ravel(), np.full(cx.size, hz)], axis=1)
                )
                pts_list.append(
                    np.stack([cx.ravel(), cy.ravel(), np.full(cx.size, -hz)], axis=1)
                )
                local = np.concatenate(pts_list, axis=0)
            else:
                # Axis-aligned box faces sampled uniformly
                nx = max(6, int(np.ceil(sx / step_m)) + 1)
                ny = max(6, int(np.ceil(sy / step_m)) + 1)
                nz = max(6, int(np.ceil(sz / step_m)) + 1)
                xs = np.linspace(-hx, hx, nx)
                ys = np.linspace(-hy, hy, ny)
                zs = np.linspace(-hz, hz, nz)
                # +-X faces
                yy, zz = np.meshgrid(ys, zs, indexing="ij")
                pts_list.append(np.stack([np.full(yy.size, hx), yy.ravel(), zz.ravel()], axis=1))
                pts_list.append(np.stack([np.full(yy.size, -hx), yy.ravel(), zz.ravel()], axis=1))
                # +-Y faces
                xx, zz = np.meshgrid(xs, zs, indexing="ij")
                pts_list.append(np.stack([xx.ravel(), np.full(xx.size, hy), zz.ravel()], axis=1))
                pts_list.append(np.stack([xx.ravel(), np.full(xx.size, -hy), zz.ravel()], axis=1))
                # +-Z faces
                xx, yy = np.meshgrid(xs, ys, indexing="ij")
                pts_list.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, hz)], axis=1))
                pts_list.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, -hz)], axis=1))
                local = np.concatenate(pts_list, axis=0)
            self._cached_surface_pts_local = local.astype(np.float64)

        T = self.pose_pelvis.to_matrix()
        return self._cached_surface_pts_local @ T[:3, :3].T + T[:3, 3]


def _scale_camera_intrinsics(cam: CameraExtrinsics, scale: float) -> CameraExtrinsics:
    if abs(scale - 1.0) < 1e-6:
        return cam
    w = max(16, int(round(cam.width * scale)))
    h = max(16, int(round(cam.height * scale)))
    return CameraExtrinsics(
        name=cam.name,
        parent_link=cam.parent_link,
        position_xyz=cam.position_xyz,
        quaternion_wxyz_opengl=cam.quaternion_wxyz_opengl,
        fov_y_deg=cam.fov_y_deg,
        width=w,
        height=h,
        fx=cam.fx * scale,
        fy=cam.fy * scale,
        cx=cam.cx * scale,
        cy=cam.cy * scale,
    )


def _link_transform_pelvis(parent_link: str, q_upper: Mapping[str, float]) -> np.ndarray:
    if parent_link == "torso_link":
        return compute_torso_transform_pelvis(q_upper)
    if parent_link == "left_wrist_yaw_link":
        return compute_arm_fk_pelvis("left", q_upper)["wrist"]
    if parent_link == "right_wrist_yaw_link":
        return compute_arm_fk_pelvis("right", q_upper)["wrist"]
    raise ValueError(f"Unsupported camera parent link: {parent_link!r}")


class SyntheticRGBDScene:
    """Real pinhole Z-buffer RGB-D renderer using G1 extrinsics SSOT."""

    def __init__(
        self,
        objects: Optional[Sequence[SyntheticObject]] = None,
        extrinsics_path: Optional[Union[str, Path]] = None,
        render_scale: float = 0.25,
        depth_noise_std_m: float = 0.0015,
        seed: int = 42,
    ) -> None:
        ext_path = (
            Path(extrinsics_path)
            if extrinsics_path is not None
            else get_repo_root() / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
        )
        raw_cams = load_camera_extrinsics(ext_path)
        self.render_scale = float(render_scale)
        self.cameras: Dict[str, CameraExtrinsics] = {
            c.name: _scale_camera_intrinsics(c, self.render_scale) for c in raw_cams
        }
        self.depth_noise_std_m = float(depth_noise_std_m)
        self._rng = np.random.default_rng(seed)
        self.objects: Dict[str, SyntheticObject] = {}
        self._last_unoccluded_px: Dict[str, Dict[str, int]] = {}
        for obj in objects or ():
            self.register_object(obj)

    def register_object(self, obj: SyntheticObject) -> None:
        self.objects[obj.object_id] = obj

    def remove_object(self, object_id: str) -> None:
        self.objects.pop(object_id, None)

    def clear_objects(self) -> None:
        self.objects.clear()
        self._last_unoccluded_px.clear()

    def get_unoccluded_pixel_count(self, camera_name: str, object_id: str) -> int:
        """Diagnostic-only helper to verify ground-truth occlusion in Phase 2 tests."""
        return self._last_unoccluded_px.get(camera_name, {}).get(object_id, 0)

    def _splat_object(
        self,
        pts_pelvis: np.ndarray,
        T_cam_pelvis_cv: np.ndarray,
        cam: CameraExtrinsics,
        depth_buf: np.ndarray,
        inst_buf: Optional[np.ndarray] = None,
        rgb_buf: Optional[np.ndarray] = None,
        obj_idx: int = 0,
        color_rgb: Tuple[int, int, int] = (200, 200, 200),
    ) -> int:
        """Project surface points into Z-buffer with 2x2 splat to eliminate pinhole cracks."""
        pts_cam = pts_pelvis @ T_cam_pelvis_cv[:3, :3].T + T_cam_pelvis_cv[:3, 3]
        zs = pts_cam[:, 2]
        valid = zs > 0.04
        if not np.any(valid):
            return 0
        pts_cam = pts_cam[valid]
        zs = zs[valid]
        us = np.rint(cam.fx * (pts_cam[:, 0] / zs) + cam.cx).astype(np.int64)
        vs = np.rint(cam.fy * (pts_cam[:, 1] / zs) + cam.cy).astype(np.int64)

        w, h = cam.width, cam.height
        in_bounds = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        if not np.any(in_bounds):
            return 0
        us = us[in_bounds]
        vs = vs[in_bounds]
        zs = zs[in_bounds]

        # Track unoccluded pixel footprint for this single object
        obj_mask = np.zeros((h, w), dtype=bool)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu = np.clip(us + du, 0, w - 1)
            vv = np.clip(vs + dv, 0, h - 1)
            obj_mask[vv, uu] = True
            # Deterministic closer-depth update (sort descending so min z wins last)
            order = np.argsort(-zs)
            uu_s = uu[order]
            vv_s = vv[order]
            zz_s = zs[order]
            closer = zz_s < depth_buf[vv_s, uu_s]
            depth_buf[vv_s[closer], uu_s[closer]] = zz_s[closer]
            if inst_buf is not None:
                inst_buf[vv_s[closer], uu_s[closer]] = obj_idx
            if rgb_buf is not None:
                rgb_buf[vv_s[closer], uu_s[closer]] = color_rgb
        return int(np.count_nonzero(obj_mask))

    def capture_frame(
        self, camera_name: str, q_upper: Mapping[str, float]
    ) -> RGBDFrame:
        if camera_name not in self.cameras:
            raise KeyError(
                f"Unknown camera {camera_name!r}; available={sorted(self.cameras)}"
            )
        cam = self.cameras[camera_name]
        T_pelvis_link = _link_transform_pelvis(cam.parent_link, q_upper)
        T_link_cam_cv = extrinsics_to_link_T_cam_cv(cam)
        T_pelvis_cam_cv = T_pelvis_link @ T_link_cam_cv
        T_cam_pelvis_cv = np.linalg.inv(T_pelvis_cam_cv)

        h, w = cam.height, cam.width
        depth_buf = np.full((h, w), np.inf, dtype=np.float64)
        inst_buf = np.zeros((h, w), dtype=np.int32)
        rgb_buf = np.full((h, w, 3), 24, dtype=np.uint8)
        id_to_index: Dict[str, int] = {}
        unoccluded_map: Dict[str, int] = {}

        # Adaptive point sampling step so objects at 0.25-0.8 m produce watertight masks
        sample_step = max(0.005, 0.007 if self.render_scale <= 0.35 else 0.004)

        for idx, (obj_id, obj) in enumerate(self.objects.items(), start=1):
            id_to_index[obj_id] = idx
            pts = obj.sample_surface_points_pelvis(step_m=sample_step)
            unocc_px = self._splat_object(
                pts_pelvis=pts,
                T_cam_pelvis_cv=T_cam_pelvis_cv,
                cam=cam,
                depth_buf=depth_buf,
                inst_buf=inst_buf,
                rgb_buf=rgb_buf,
                obj_idx=idx,
                color_rgb=obj.color_rgb,
            )
            unoccluded_map[obj_id] = unocc_px

        self._last_unoccluded_px[camera_name] = unoccluded_map

        # Convert inf background to 0.0 and apply optional sensor depth noise
        valid_depth = np.isfinite(depth_buf)
        depth_out = np.zeros((h, w), dtype=np.float64)
        if np.any(valid_depth):
            vals = depth_buf[valid_depth]
            if self.depth_noise_std_m > 0.0:
                noise = self._rng.normal(0.0, self.depth_noise_std_m, size=vals.shape)
                vals = np.maximum(0.04, vals + noise)
            depth_out[valid_depth] = vals

        return RGBDFrame(
            camera_name=camera_name,
            parent_link=cam.parent_link,
            extrinsics=cam,
            T_pelvis_link=T_pelvis_link,
            depth_m=depth_out,
            rgb=rgb_buf,
            instance_id_map=inst_buf,
            object_id_to_index=id_to_index,
        )
