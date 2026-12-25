"""Genesis (genesis-world) GPU PBR Rasterizer simulation environment & camera alignment."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from roboticx_sim_harness.backends.camera_alignment import (
    extrinsics_to_link_T_cam_gl,
    load_camera_extrinsics,
    quat_wxyz_to_rotmat,
)
from roboticx_sim_harness.backends.mujoco_sim_env import build_default_tabletop_objects
from roboticx_sim_harness.backends.scene_asset_loader import (
    SceneAssetBundle,
    bundle_to_synthetic_objects,
    compile_static_collision_mjcf,
)
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.g1_specs import (
    ALL_G1_29DOF_JOINTS,
    ArmName,
    G1JointMapper,
    LEG_JOINT_NAMES,
    UPPER_BODY_JOINT_NAMES,
    compute_arm_fk_pelvis,
    compute_torso_transform_pelvis,
)
from roboticx_sim_harness.core.schemas import CameraExtrinsics
from roboticx_sim_harness.perception.rgbd_types import RGBDFrame
from roboticx_sim_harness.perception.synthetic_rgbd import SyntheticRGBDScene


def _to_numpy(val: Any, env_idx: int = 0) -> np.ndarray:
    """Convert a CUDA/CPU torch.Tensor or array-like to a 1D/ND numpy array."""
    if val is None:
        return np.array([], dtype=np.float64)
    if hasattr(val, "detach"):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    if arr.ndim == 2 and env_idx >= 0 and env_idx < arr.shape[0]:
        return np.asarray(arr[env_idx], dtype=np.float64)
    return np.asarray(arr)


def compute_genesis_camera_pose(
    T_world_link: np.ndarray,
    cam: CameraExtrinsics,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Genesis camera (pos, lookat, up) in world coordinates from OpenGL extrinsics.

    In OpenGL camera convention:
      - ``-Z`` is the forward optical axis (``lookat = pos - R[:, 2]``)
      - ``+Y`` is the camera up axis (``up = R[:, 1]``)
      - ``+X`` is the camera right axis
    """
    T_link_cam_gl = extrinsics_to_link_T_cam_gl(cam)
    T_world_cam_gl = np.asarray(T_world_link, dtype=np.float64) @ T_link_cam_gl
    pos = T_world_cam_gl[:3, 3].copy()
    forward = -T_world_cam_gl[:3, 2]
    up = T_world_cam_gl[:3, 1].copy()
    lookat = pos + forward
    return pos, lookat, up


def _apply_rgb_domain_randomization(
    rgb: np.ndarray,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Apply mild deterministic exposure/tint jitter without altering geometry."""
    gain = float(params.get("exposure_gain", 1.0))
    tint = np.asarray(params.get("rgb_tint", [1.0, 1.0, 1.0]), dtype=np.float32)
    bias = float(params.get("brightness_bias", 0.0))
    out = rgb.astype(np.float32) * gain * tint.reshape((1, 1, 3)) + bias
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class GenesisInteractiveSimEnv:
    """Interactive Genesis tabletop environment with EGL PBR Rasterizer & local fallback.

    Retains exact API parity with ``MuJoCoInteractiveSimEnv`` (``CameraObservationProvider``
    + physics stepping + contact forces + physical delta queries for judging).
    """

    def __init__(
        self,
        mjcf_path: Optional[Union[str, Path]] = None,
        extrinsics_path: Optional[Union[str, Path]] = None,
        render_width: int = 320,
        render_height: int = 240,
        n_envs: int = 1,
        backend_device: str = "gpu",
        renderer: str = "rasterizer",
        antialiasing: bool = False,
        domain_randomization: bool = False,
        prefer_genesis: bool = True,
        mapper: Optional[G1JointMapper] = None,
        scene_bundle: Optional[SceneAssetBundle] = None,
        use_static_collision_boxes: bool = True,
        use_coacd_for_dynamic: bool = True,
        show_collision_overlay: bool = False,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.scene_bundle = scene_bundle
        self.use_static_collision_boxes = bool(use_static_collision_boxes)
        self.use_coacd_for_dynamic = bool(use_coacd_for_dynamic)
        self.show_collision_overlay = bool(show_collision_overlay)
        if mjcf_path is not None:
            self.mjcf_path = Path(mjcf_path)
        elif scene_bundle is not None:
            self.mjcf_path = get_repo_root() / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"
        else:
            self.mjcf_path = get_repo_root() / "assets/g1_29dof/mjcf/g1_29dof_tabletop_scene.xml"
        self.extrinsics_path = (
            Path(extrinsics_path)
            if extrinsics_path is not None
            else get_repo_root() / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
        )
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.n_envs = max(1, int(n_envs))
        self.backend_device = str(backend_device).lower()
        self.renderer_type = str(renderer).lower()
        self.antialiasing = bool(antialiasing)
        self.domain_randomization = bool(domain_randomization)
        self.init_error: Optional[str] = None

        self._extrinsics: Dict[str, CameraExtrinsics] = {
            c.name: c for c in load_camera_extrinsics(self.extrinsics_path)
        }
        self._gs: Any = None
        self._scene: Any = None
        self._entity: Any = None
        self._static_visual_entity: Any = None
        self._static_collision_entity: Any = None
        self._dynamic_entities: Dict[str, Any] = {}
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self._gs_cameras: Dict[str, Any] = {}
        self._dof_idx_map: Dict[str, int] = {}
        self._leg_dof_indices: List[int] = []
        self._upper_dof_names: List[str] = []
        self._upper_dof_indices: List[int] = []
        self._active_device: str = "fallback"
        self._dr_params: Dict[str, Any] = {
            "exposure_gain": 1.0,
            "rgb_tint": [1.0, 1.0, 1.0],
            "brightness_bias": 0.0,
        }
        if self.domain_randomization:
            self.randomize_visual_domain(seed=0)

        if scene_bundle is not None and scene_bundle.dynamic_objects:
            fallback_objs = bundle_to_synthetic_objects(scene_bundle)
        else:
            fallback_objs = build_default_tabletop_objects()
        self._fallback_scene = SyntheticRGBDScene(
            objects=fallback_objs,
            extrinsics_path=self.extrinsics_path,
            render_scale=min(1.0, self.render_width / 640.0),
        )
        self._initial_state: Dict[str, float] = {
            "pelvis_z_m": float(scene_bundle.robot_spawn_xyz[2]) if scene_bundle is not None else 0.79,
            "mug_z_m": 0.875,
            "carry_box_z_m": 0.87,
            "drawer_slide_m": 0.0,
            "cabinet_door_rad": 0.0,
        }
        self._initial_dynamic_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if scene_bundle is not None:
            for obj in scene_bundle.dynamic_objects:
                self._initial_state[f"{obj.object_id}_z_m"] = float(obj.pose_xyz[2])
                self._initial_dynamic_poses[obj.object_id] = (
                    np.asarray(obj.pose_xyz, dtype=np.float64),
                    np.asarray(obj.quat_wxyz, dtype=np.float64),
                )
        self._mock_state: Dict[str, float] = dict(self._initial_state)

        if prefer_genesis and self.mjcf_path.exists():
            self._init_genesis()

    def _init_genesis(self) -> None:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                import genesis as gs  # type: ignore[import-not-found]
        except ImportError as exc:
            self.init_error = f"genesis not installed: {exc}"
            return

        try:
            with contextlib.redirect_stdout(sys.stderr):
                target_backend = gs.gpu if self.backend_device == "gpu" else gs.cpu
                active_device = "gpu" if self.backend_device == "gpu" else "cpu"
                if not getattr(gs, "_initialized", False):
                    try:
                        gs.init(backend=target_backend, logging_level="warning")
                    except Exception as gpu_exc:
                        if target_backend is gs.gpu:
                            gs.init(backend=gs.cpu, logging_level="warning")
                            active_device = "cpu"
                            self.init_error = f"gpu init failed, fell back to cpu: {gpu_exc}"
                        else:
                            raise
                else:
                    active_device = (
                        "gpu" if getattr(gs, "backend", None) == gs.gpu else self.backend_device
                    )

                renderer_obj: Any
                if self.renderer_type == "raytracer" and hasattr(gs.renderers, "RayTracer"):
                    hdri = self.scene_bundle.hdri_path if self.scene_bundle is not None else None
                    if hdri is not None and hdri.exists():
                        try:
                            env_surface = gs.surfaces.Emission(
                                emissive_texture=gs.textures.ImageTexture(image_path=str(hdri))
                            )
                            renderer_obj = gs.renderers.RayTracer(env_surface=env_surface)
                        except Exception:
                            renderer_obj = gs.renderers.RayTracer()
                    else:
                        renderer_obj = gs.renderers.RayTracer()
                else:
                    renderer_obj = gs.renderers.Rasterizer()

                scene = gs.Scene(
                    sim_options=gs.options.SimOptions(dt=0.002),
                    vis_options=gs.options.VisOptions(show_world_frame=False),
                    renderer=renderer_obj,
                    show_viewer=False,
                )

                static_visual_entity: Any = None
                static_collision_entity: Any = None
                dynamic_entities: Dict[str, Any] = {}

                if self.scene_bundle is None:
                    entity = scene.add_entity(gs.morphs.MJCF(file=str(self.mjcf_path)))
                else:
                    bundle = self.scene_bundle
                    spawn_yaw_deg = math.degrees(float(bundle.robot_spawn_yaw_rad))
                    entity = scene.add_entity(
                        gs.morphs.MJCF(
                            file=str(self.mjcf_path),
                            pos=tuple(bundle.robot_spawn_xyz),
                            euler=(0.0, 0.0, spawn_yaw_deg),
                        )
                    )

                    # Static PBR room visual layer: ALWAYS convexify=False
                    if bundle.static_visual_glb is not None and bundle.static_visual_glb.exists():
                        static_kwargs: Dict[str, Any] = {
                            "file": str(bundle.static_visual_glb),
                            "fixed": True,
                            "collision": not self.use_static_collision_boxes,
                            "convexify": False,
                            "decimate": False,
                            "euler": tuple(bundle.static_visual_euler_deg),
                            "scale": float(bundle.static_visual_scale),
                        }
                        if hasattr(gs.morphs.Mesh, "model_fields"):
                            fields = gs.morphs.Mesh.model_fields
                            if "watertighten" in fields:
                                static_kwargs["watertighten"] = 0
                            if "decompose_nonconvex" in fields:
                                static_kwargs["decompose_nonconvex"] = False
                            if (
                                "file_meshes_are_zup" in fields
                                and tuple(bundle.static_visual_euler_deg) == (0.0, 0.0, 0.0)
                            ):
                                static_kwargs["file_meshes_are_zup"] = True
                        static_visual_entity = scene.add_entity(gs.morphs.Mesh(**static_kwargs))

                    # Static rigid-box collision layer compiled into a single MJCF entity
                    if self.use_static_collision_boxes and bundle.static_boxes:
                        if self._tmp_dir is None:
                            self._tmp_dir = tempfile.TemporaryDirectory(prefix="genesis_scene_col_")
                        col_mjcf_path = Path(self._tmp_dir.name) / f"{bundle.scene_id}_static_colliders.xml"
                        compile_static_collision_mjcf(bundle, output_path=col_mjcf_path)
                        try:
                            col_morph = gs.morphs.MJCF(
                                file=str(col_mjcf_path),
                                collision=True,
                                visualization=self.show_collision_overlay,
                            )
                        except TypeError:
                            col_morph = gs.morphs.MJCF(file=str(col_mjcf_path))
                        static_collision_entity = scene.add_entity(col_morph)

                    # Dynamic interactive objects with independent visual .glb + optional CoACD convexify
                    has_coacd_opts = hasattr(gs.options, "CoacdOptions")
                    mesh_fields = getattr(gs.morphs.Mesh, "model_fields", {})
                    for obj in bundle.dynamic_objects:
                        mesh_path: Optional[Path] = None
                        if obj.visual_glb is not None and obj.visual_glb.exists():
                            mesh_path = obj.visual_glb
                        elif obj.collision_mesh is not None and obj.collision_mesh.exists():
                            mesh_path = obj.collision_mesh

                        if mesh_path is not None:
                            use_coacd = bool(obj.convexify and self.use_coacd_for_dynamic)
                            mesh_kwargs: Dict[str, Any] = {
                                "file": str(mesh_path),
                                "fixed": False,
                                "pos": tuple(obj.pose_xyz),
                                "scale": float(obj.scale),
                                "convexify": use_coacd,
                            }
                            if not use_coacd:
                                # Fast single convex hull: avoids >10min CoACD / SDF preprocessing on high-poly GLBs
                                # while retaining full PBR visual mesh rendering.
                                mesh_kwargs["convexify"] = True
                                mesh_kwargs["decimate"] = False
                                if "watertighten" in mesh_fields:
                                    mesh_kwargs["watertighten"] = 0
                                if "decompose_nonconvex" in mesh_fields:
                                    mesh_kwargs["decompose_nonconvex"] = False
                                if "decompose_object_error_threshold" in mesh_fields:
                                    mesh_kwargs["decompose_object_error_threshold"] = float("inf")
                                if "recompute_inertia" in mesh_fields:
                                    mesh_kwargs["recompute_inertia"] = False
                            if (
                                "file_meshes_are_zup" in mesh_fields
                                and obj.euler_xyz_deg is None
                            ):
                                mesh_kwargs["file_meshes_are_zup"] = True
                            if obj.euler_xyz_deg is not None:
                                mesh_kwargs["euler"] = tuple(obj.euler_xyz_deg)
                            else:
                                mesh_kwargs["quat"] = tuple(obj.quat_wxyz)
                            if use_coacd and has_coacd_opts:
                                mesh_kwargs["coacd_options"] = gs.options.CoacdOptions(
                                    threshold=float(obj.coacd_threshold)
                                )
                            dynamic_entities[obj.object_id] = scene.add_entity(
                                gs.morphs.Mesh(**mesh_kwargs)
                            )
                        else:
                            dynamic_entities[obj.object_id] = scene.add_entity(
                                gs.morphs.Box(
                                    pos=tuple(obj.pose_xyz),
                                    size=tuple(obj.bbox_size_xyz),
                                    fixed=False,
                                )
                            )

                gs_cameras: Dict[str, Any] = {}
                for cam_name, cam_ext in self._extrinsics.items():
                    gs_cameras[cam_name] = scene.add_camera(
                        res=(self.render_width, self.render_height),
                        pos=(0.5, 0.0, 1.5),
                        lookat=(0.45, 0.0, 0.85),
                        up=(0.0, 0.0, 1.0),
                        fov=float(cam_ext.fov_y_deg),
                        GUI=False,
                    )

                if self.n_envs > 1:
                    scene.build(n_envs=self.n_envs)
                else:
                    scene.build()

                # Map joints strictly by canonical name using non-deprecated dofs_idx_local
                dof_idx_map: Dict[str, int] = {}
                for name in list(ALL_G1_29DOF_JOINTS) + [
                    "drawer_slide_joint",
                    "cabinet_door_hinge",
                ]:
                    try:
                        joint = entity.get_joint(name)
                        local_dofs = joint.dofs_idx_local
                        if local_dofs is not None and len(local_dofs) > 0:
                            dof_idx_map[name] = int(local_dofs[0])
                    except Exception:
                        continue

                leg_indices = [dof_idx_map[n] for n in LEG_JOINT_NAMES if n in dof_idx_map]
                upper_names = [n for n in UPPER_BODY_JOINT_NAMES if n in dof_idx_map]
                upper_indices = [dof_idx_map[n] for n in upper_names]

                # Apply PD gains and torque limits on upper-body joints (S0 keeps legs isolated)
                kp_map, kd_map = self.mapper.default_gains()
                if upper_indices:
                    kps = np.array([kp_map[n] for n in upper_names], dtype=np.float32)
                    kvs = np.array([kd_map[n] for n in upper_names], dtype=np.float32)
                    lims = np.array(
                        [self.mapper.specs[n].torque_limit_nm for n in upper_names],
                        dtype=np.float32,
                    )
                    entity.set_dofs_kp(kps, dofs_idx_local=upper_indices)
                    entity.set_dofs_kv(kvs, dofs_idx_local=upper_indices)
                    entity.set_dofs_force_range(-lims, lims, dofs_idx_local=upper_indices)

            self._gs = gs
            self._scene = scene
            self._entity = entity
            self._static_visual_entity = static_visual_entity
            self._static_collision_entity = static_collision_entity
            self._dynamic_entities = dynamic_entities
            self._gs_cameras = gs_cameras
            self._dof_idx_map = dof_idx_map
            self._leg_dof_indices = leg_indices
            self._upper_dof_names = upper_names
            self._upper_dof_indices = upper_indices
            self._active_device = active_device
            self._initial_state = self.get_physical_scene_state()
            self._initial_dynamic_poses = {
                oid: (
                    np.asarray(pose["pos_xyz"], dtype=np.float64),
                    np.asarray(pose["quat_wxyz"], dtype=np.float64),
                )
                for oid, pose in self.get_dynamic_object_poses().items()
            }
        except Exception as exc:
            self.init_error = f"genesis init failed: {exc}"
            self._scene = None
            self._entity = None
            self._gs_cameras = {}
            self._active_device = "fallback"

    @property
    def backend_name(self) -> str:
        if self._scene is None or self._entity is None:
            return "genesis_synthetic_fallback"
        mode = "raytracer" if self.renderer_type == "raytracer" else "rasterizer"
        return f"genesis_{self._active_device}_{mode}"

    @property
    def is_live(self) -> bool:
        return self._scene is not None and self._entity is not None

    def randomize_visual_domain(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """Generate deterministic visual domain randomization parameters (exposure/tint)."""
        rng = np.random.default_rng(seed)
        self._dr_params = {
            "exposure_gain": round(float(rng.uniform(0.88, 1.12)), 4),
            "rgb_tint": [round(float(v), 4) for v in rng.uniform(0.94, 1.06, size=3)],
            "brightness_bias": round(float(rng.uniform(-6.0, 6.0)), 3),
        }
        return dict(self._dr_params)

    def _format_dof_values(self, values_1d: SequenceLike) -> np.ndarray:
        arr = np.asarray(values_1d, dtype=np.float32)
        if self.n_envs > 1:
            return np.tile(arr.reshape(1, -1), (self.n_envs, 1))
        return arr

    def step_physics(
        self,
        upper_body_targets: Mapping[str, float],
        steps: int = 10,
    ) -> None:
        """Advance Genesis physics while S0 holds lower-body 12 DOF strictly isolated."""
        if not self.is_live:
            return
        # Explicitly ignore any leg keys to enforce S0 lower-body isolation
        upper_cmd = [
            float(upper_body_targets.get(name, 0.0)) for name in self._upper_dof_names
        ]
        leg_zero = [0.0] * len(self._leg_dof_indices)
        n_steps = max(1, int(steps))
        for _ in range(n_steps):
            if self._leg_dof_indices:
                self._entity.set_dofs_position(
                    self._format_dof_values(leg_zero),
                    dofs_idx_local=self._leg_dof_indices,
                    zero_velocity=True,
                )
            if self._upper_dof_indices:
                self._entity.control_dofs_position(
                    self._format_dof_values(upper_cmd),
                    dofs_idx_local=self._upper_dof_indices,
                )
            self._scene.step()

    def get_eef_contact_force_n(self, arm: ArmName, env_idx: int = 0) -> float:
        """Read 3D net contact force magnitude (N) at the wrist link."""
        if not self.is_live:
            return 0.0
        try:
            link = self._entity.get_link(f"{arm}_wrist_yaw_link")
            forces_all = self._entity.get_links_net_contact_force()
            arr = forces_all.detach().cpu().numpy() if hasattr(forces_all, "detach") else np.asarray(forces_all)
            if arr.ndim == 3:
                vec = arr[env_idx, int(link.idx_local)]
            else:
                vec = arr[int(link.idx_local)]
            return float(np.linalg.norm(vec[:3]))
        except Exception:
            return 0.0

    def get_physical_scene_state(self, env_idx: int = 0) -> Dict[str, float]:
        """Read world link heights, drawer slide, cabinet hinge angle, and pelvis z."""
        if not self.is_live:
            return dict(self._mock_state)
        state: Dict[str, float] = {}
        for link_name, key, default_val in (
            ("pelvis", "pelvis_z_m", 0.79),
            ("mug_01", "mug_z_m", 0.875),
            ("carry_box_01", "carry_box_z_m", 0.87),
        ):
            try:
                pos = _to_numpy(self._entity.get_link(link_name).get_pos(), env_idx=env_idx)
                state[key] = float(pos[2])
            except Exception:
                state[key] = default_val
        for j_name, key in (
            ("drawer_slide_joint", "drawer_slide_m"),
            ("cabinet_door_hinge", "cabinet_door_rad"),
        ):
            idx = self._dof_idx_map.get(j_name)
            if idx is None:
                state[key] = 0.0
            else:
                vals = _to_numpy(
                    self._entity.get_dofs_position(dofs_idx_local=[idx]),
                    env_idx=env_idx,
                )
                state[key] = float(np.ravel(vals)[0])
        for oid, dyn_ent in self._dynamic_entities.items():
            try:
                pos = _to_numpy(dyn_ent.get_pos(), env_idx=env_idx)
                state[f"{oid}_z_m"] = float(pos[2])
            except Exception:
                state[f"{oid}_z_m"] = self._initial_state.get(f"{oid}_z_m", 0.0)
        return state

    def get_dynamic_object_poses(self, env_idx: int = 0) -> Dict[str, Dict[str, Any]]:
        """Return world-frame pos/quat for every dynamic object in the loaded SceneAssetBundle."""
        poses: Dict[str, Dict[str, Any]] = {}
        if not self.is_live:
            if self.scene_bundle is not None:
                for obj in self.scene_bundle.dynamic_objects:
                    init_p, init_q = self._initial_dynamic_poses.get(
                        obj.object_id,
                        (
                            np.asarray(obj.pose_xyz, dtype=np.float64),
                            np.asarray(obj.quat_wxyz, dtype=np.float64),
                        ),
                    )
                    z_val = float(self._mock_state.get(f"{obj.object_id}_z_m", init_p[2]))
                    poses[obj.object_id] = {
                        "pos_xyz": [float(init_p[0]), float(init_p[1]), z_val],
                        "quat_wxyz": [float(v) for v in init_q],
                    }
            return poses
        for oid, dyn_ent in self._dynamic_entities.items():
            try:
                pos = _to_numpy(dyn_ent.get_pos(), env_idx=env_idx)
                quat = _to_numpy(dyn_ent.get_quat(), env_idx=env_idx)
                poses[oid] = {
                    "pos_xyz": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "quat_wxyz": [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])],
                }
            except Exception:
                continue
        return poses

    def get_physical_deltas(self, env_idx: int = 0) -> Dict[str, float]:
        cur = self.get_physical_scene_state(env_idx=env_idx)
        deltas: Dict[str, float] = {
            "pelvis_z_m": cur["pelvis_z_m"],
            "mug_lifted_m": round(cur["mug_z_m"] - self._initial_state["mug_z_m"], 4),
            "box_lifted_m": round(cur["carry_box_z_m"] - self._initial_state["carry_box_z_m"], 4),
            "drawer_opened_m": round(cur["drawer_slide_m"] - self._initial_state["drawer_slide_m"], 4),
            "door_angle_rad": round(cur["cabinet_door_rad"] - self._initial_state["cabinet_door_rad"], 4),
        }
        cur_poses = self.get_dynamic_object_poses(env_idx=env_idx)
        for oid, (init_p, _init_q) in self._initial_dynamic_poses.items():
            cur_z = cur.get(f"{oid}_z_m", float(init_p[2]))
            deltas[f"{oid}_lifted_m"] = round(float(cur_z - init_p[2]), 4)
            if oid in cur_poses:
                p_now = np.asarray(cur_poses[oid]["pos_xyz"], dtype=np.float64)
                deltas[f"{oid}_disp_m"] = round(float(np.linalg.norm(p_now - init_p)), 4)
        return deltas

    def run_physics_settle_qc(
        self,
        steps: int = 250,
        max_drift_m: float = 0.05,
        env_idx: int = 0,
    ) -> Dict[str, Any]:
        """Run a zero-action physics settle smoke check verifying no explosions, NaNs, or excessive drift."""
        before = self.get_dynamic_object_poses(env_idx=env_idx)
        q_zero = {name: 0.0 for name in UPPER_BODY_JOINT_NAMES}
        if self.is_live:
            self.step_physics(q_zero, steps=steps)
        after = self.get_dynamic_object_poses(env_idx=env_idx)
        per_obj_drift: Dict[str, float] = {}
        nan_detected = False
        worst_drift = 0.0
        for oid, p_after_dict in after.items():
            p_after = np.asarray(p_after_dict["pos_xyz"], dtype=np.float64)
            q_after = np.asarray(p_after_dict["quat_wxyz"], dtype=np.float64)
            if not (np.all(np.isfinite(p_after)) and np.all(np.isfinite(q_after))):
                nan_detected = True
                per_obj_drift[oid] = float("inf")
                worst_drift = float("inf")
                continue
            p_before = np.asarray(
                before.get(oid, p_after_dict)["pos_xyz"], dtype=np.float64
            )
            drift = float(np.linalg.norm(p_after - p_before))
            per_obj_drift[oid] = round(drift, 5)
            worst_drift = max(worst_drift, drift)
        passed = (not nan_detected) and (worst_drift <= float(max_drift_m))
        return {
            "passed": passed,
            "steps": int(steps),
            "max_drift_limit_m": float(max_drift_m),
            "max_drift_m": round(worst_drift, 5) if math.isfinite(worst_drift) else None,
            "per_object_drift_m": per_obj_drift,
            "nan_detected": nan_detected,
        }

    def set_mock_deltas(self, **deltas: float) -> None:
        if self.is_live:
            raise RuntimeError("set_mock_deltas is only available in fallback mode.")
        if "mug_lifted_m" in deltas:
            self._mock_state["mug_z_m"] = self._initial_state["mug_z_m"] + float(deltas["mug_lifted_m"])
        if "box_lifted_m" in deltas:
            self._mock_state["carry_box_z_m"] = self._initial_state["carry_box_z_m"] + float(deltas["box_lifted_m"])
        if "drawer_opened_m" in deltas:
            self._mock_state["drawer_slide_m"] = self._initial_state["drawer_slide_m"] + float(deltas["drawer_opened_m"])
        if "door_angle_rad" in deltas:
            self._mock_state["cabinet_door_rad"] = self._initial_state["cabinet_door_rad"] + float(deltas["door_angle_rad"])

    def _get_scaled_camera(self, camera_name: str) -> CameraExtrinsics:
        cam = self._extrinsics[camera_name]
        scale_x = self.render_width / float(cam.width)
        scale_y = self.render_height / float(cam.height)
        return cam.model_copy(
            update={
                "width": self.render_width,
                "height": self.render_height,
                "fx": cam.fx * scale_x,
                "fy": cam.fy * scale_y,
                "cx": cam.cx * scale_x,
                "cy": cam.cy * scale_y,
            }
        )

    def _get_link_T_pelvis(self, parent_link: str, q_upper: Mapping[str, float]) -> np.ndarray:
        if parent_link == "torso_link":
            return compute_torso_transform_pelvis(q_upper)
        if parent_link == "left_wrist_yaw_link":
            return compute_arm_fk_pelvis("left", q_upper)["wrist"]
        return compute_arm_fk_pelvis("right", q_upper)["wrist"]

    def capture_frame(
        self,
        camera_name: str,
        q_upper: Mapping[str, float],
        include_segmentation: bool = False,
        env_idx: int = 0,
    ) -> RGBDFrame:
        """Render synchronized RGB-D (+ optional segmentation) frame via Genesis Rasterizer or fallback."""
        if not self.is_live:
            frame = self._fallback_scene.capture_frame(camera_name, q_upper)
            if self.domain_randomization:
                frame.rgb = _apply_rgb_domain_randomization(frame.rgb, self._dr_params)
            return frame

        cam = self._extrinsics[camera_name]
        gs_cam = self._gs_cameras[camera_name]

        # Sync upper-body joint positions if provided (legs stay under S0 isolation)
        sync_names = [n for n in self._upper_dof_names if n in q_upper]
        if sync_names:
            sync_indices = [self._dof_idx_map[n] for n in sync_names]
            sync_vals = [float(q_upper[n]) for n in sync_names]
            self._entity.set_dofs_position(
                self._format_dof_values(sync_vals),
                dofs_idx_local=sync_indices,
                zero_velocity=True,
            )

        # Read live parent link world pose from Genesis and align camera strictly via OpenGL extrinsics
        parent_link = self._entity.get_link(cam.parent_link)
        pos_w = _to_numpy(parent_link.get_pos(), env_idx=env_idx)
        quat_w = _to_numpy(parent_link.get_quat(), env_idx=env_idx)
        T_world_link = np.eye(4, dtype=np.float64)
        T_world_link[:3, :3] = quat_wxyz_to_rotmat(quat_w)
        T_world_link[:3, 3] = pos_w[:3]

        cam_pos, cam_lookat, cam_up = compute_genesis_camera_pose(T_world_link, cam)
        gs_cam.set_pose(pos=cam_pos, lookat=cam_lookat, up=cam_up)

        render_out = gs_cam.render(
            rgb=True,
            depth=True,
            segmentation=include_segmentation,
            antialiasing=self.antialiasing,
        )
        rgb_raw, depth_raw, seg_raw, _normal_raw = render_out
        rgb_np = _to_numpy(rgb_raw, env_idx=-1)
        if rgb_np.dtype != np.uint8:
            if float(np.nanmax(rgb_np)) <= 1.5:
                rgb_np = np.clip(rgb_np * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                rgb_np = np.clip(rgb_np, 0.0, 255.0).astype(np.uint8)
        if self.domain_randomization:
            rgb_np = _apply_rgb_domain_randomization(rgb_np, self._dr_params)

        depth_np = _to_numpy(depth_raw, env_idx=-1).astype(np.float64, copy=True)
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=0.0, neginf=0.0)
        depth_np[depth_np < 0.0] = 0.0

        seg_map: Optional[np.ndarray] = None
        if include_segmentation and seg_raw is not None:
            seg_map = _to_numpy(seg_raw, env_idx=-1).astype(np.int32, copy=True)

        return RGBDFrame(
            camera_name=camera_name,
            parent_link=cam.parent_link,
            extrinsics=self._get_scaled_camera(camera_name),
            T_pelvis_link=self._get_link_T_pelvis(cam.parent_link, q_upper),
            depth_m=depth_np,
            rgb=rgb_np,
            instance_id_map=seg_map,
        )

    def reset(self) -> None:
        if not self.is_live:
            self._mock_state = dict(self._initial_state)
            return
        self._scene.reset()
        self._initial_state = self.get_physical_scene_state()

    def close(self) -> None:
        self._gs_cameras.clear()
        self._dynamic_entities.clear()
        self._static_visual_entity = None
        self._static_collision_entity = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
        self._entity = None
        self._scene = None
        self._gs = None


SequenceLike = Union[List[float], Tuple[float, ...], np.ndarray]
