"""Stage B interactive MuJoCo tabletop environment with offscreen RGB-D & hybrid task judge."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics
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
from roboticx_sim_harness.core.schemas import CameraExtrinsics, Pose6D
from roboticx_sim_harness.perception.rgbd_types import RGBDFrame
from roboticx_sim_harness.perception.synthetic_rgbd import (
    SyntheticObject,
    SyntheticRGBDScene,
)
from roboticx_sim_harness.runtime.orchestrator import EpisodeReplayLog
from roboticx_sim_harness.runtime.s2_client import S2ReasoningBackend
from roboticx_sim_harness.training.curriculum import JudgeResult

try:
    import mujoco  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS fallback
    mujoco = None


def build_default_tabletop_objects() -> List[SyntheticObject]:
    """Canonical tabletop object layout (pelvis frame, aligned with g1_29dof_tabletop_scene.xml)."""
    return [
        SyntheticObject(
            "mug_01",
            "ceramic mug",
            "drinkware",
            Pose6D(x=0.45, y=0.14, z=0.085),
            (0.08, 0.08, 0.11),
            "cylinder",
            (220, 70, 56),
        ),
        SyntheticObject(
            "occluder_box",
            "occluder box",
            "obstacle",
            Pose6D(x=0.33, y=0.075, z=0.10),
            (0.05, 0.09, 0.14),
            "box",
            (92, 96, 102),
            is_occluder=True,
        ),
        SyntheticObject(
            "drawer_handle",
            "drawer handle",
            "articulated",
            Pose6D(x=0.27, y=0.22, z=0.10),
            (0.03, 0.10, 0.025),
            "box",
            (210, 210, 220),
            affordance_type="handle_pull",
        ),
        SyntheticObject(
            "cabinet_door_handle",
            "cabinet door handle",
            "articulated",
            Pose6D(x=0.37, y=-0.15, z=0.15),
            (0.03, 0.03, 0.08),
            "box",
            (216, 216, 224),
            affordance_type="door_arc_grasp",
            hinge_pivot_pelvis=(0.40, -0.34, 0.15),
            hinge_axis_pelvis=(0.0, 0.0, 1.0),
        ),
        SyntheticObject(
            "carry_box_01",
            "carry box",
            "manipulable",
            Pose6D(x=0.48, y=-0.02, z=0.08),
            (0.12, 0.24, 0.10),
            "box",
            (62, 158, 220),
        ),
    ]


class MuJoCoInteractiveSimEnv:
    """Interactive MuJoCo tabletop env with offscreen RGB-D rendering & local fallback."""

    def __init__(
        self,
        mjcf_path: Optional[Union[str, Path]] = None,
        extrinsics_path: Optional[Union[str, Path]] = None,
        render_width: int = 320,
        render_height: int = 240,
        prefer_mujoco: bool = True,
        mapper: Optional[G1JointMapper] = None,
        scene_bundle: Optional[Any] = None,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.scene_bundle = scene_bundle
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
        self._extrinsics: Dict[str, CameraExtrinsics] = {
            c.name: c for c in load_camera_extrinsics(self.extrinsics_path)
        }

        self._mj_model: Any = None
        self._mj_data: Any = None
        self._mj_renderer: Any = None
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self._initial_dynamic_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        if scene_bundle is not None and scene_bundle.dynamic_objects:
            from roboticx_sim_harness.backends.scene_asset_loader import (
                bundle_to_synthetic_objects,
            )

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
        if scene_bundle is not None:
            for obj in scene_bundle.dynamic_objects:
                self._initial_state[f"{obj.object_id}_z_m"] = float(obj.pose_xyz[2])
                self._initial_dynamic_poses[obj.object_id] = (
                    np.asarray(obj.pose_xyz, dtype=np.float64),
                    np.asarray(obj.quat_wxyz, dtype=np.float64),
                )
        self._mock_state: Dict[str, float] = dict(self._initial_state)

        if prefer_mujoco and mujoco is not None and self.mjcf_path.exists():
            self._init_mujoco()

    def _init_mujoco(self) -> None:
        assert mujoco is not None
        xml_path = self.mjcf_path
        if self.scene_bundle is not None:
            from roboticx_sim_harness.backends.scene_asset_loader import (
                compile_merged_mujoco_scene_mjcf,
            )

            if self._tmp_dir is None:
                self._tmp_dir = tempfile.TemporaryDirectory(prefix="mj_env_scene_")
            xml_path = Path(self._tmp_dir.name) / f"{self.scene_bundle.scene_id}_merged.xml"
            compile_merged_mujoco_scene_mjcf(
                robot_mjcf_path=self.mjcf_path,
                bundle=self.scene_bundle,
                output_path=xml_path,
                include_dynamic_objects=True,
            )
        self._mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._mj_data = mujoco.MjData(self._mj_model)
        for name in ALL_G1_29DOF_JOINTS:
            jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self._mj_qpos_adr[name] = int(self._mj_model.jnt_qposadr[jid])
                self._mj_dof_adr[name] = int(self._mj_model.jnt_dofadr[jid])
        mujoco.mj_forward(self._mj_model, self._mj_data)
        self._initial_state = self.get_physical_scene_state()

    @property
    def backend_name(self) -> str:
        return "mujoco_interactive" if self._mj_model is not None else "synthetic_rgbd_fallback"

    def step_physics(
        self,
        upper_body_targets: Mapping[str, float],
        steps: int = 10,
    ) -> None:
        """Advance physics while holding lower-body 12 DOF via standing PD controller."""
        if self._mj_model is None or self._mj_data is None:
            return
        assert mujoco is not None
        kp_map, kd_map = self.mapper.default_gains()
        for _ in range(max(1, int(steps))):
            for name in LEG_JOINT_NAMES:
                q_adr = self._mj_qpos_adr.get(name)
                d_adr = self._mj_dof_adr.get(name)
                if q_adr is not None and d_adr is not None:
                    self._mj_data.qpos[q_adr] = 0.0
                    self._mj_data.qvel[d_adr] = 0.0
            for act_id in range(self._mj_model.nu):
                j_id = int(self._mj_model.actuator_trnid[act_id, 0])
                j_name = mujoco.mj_id2name(
                    self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_id
                )
                if j_name in upper_body_targets and j_name in self._mj_qpos_adr:
                    q_cur = float(self._mj_data.qpos[self._mj_qpos_adr[j_name]])
                    dq_cur = float(self._mj_data.qvel[self._mj_dof_adr[j_name]])
                    err = float(upper_body_targets[j_name]) - q_cur
                    tau = kp_map[j_name] * err - kd_map[j_name] * dq_cur
                    lim = self.mapper.specs[j_name].torque_limit_nm
                    self._mj_data.ctrl[act_id] = max(-lim, min(lim, tau))
            mujoco.mj_step(self._mj_model, self._mj_data)

    def get_eef_contact_force_n(self, arm: ArmName) -> float:
        if self._mj_model is None or self._mj_data is None:
            return 0.0
        assert mujoco is not None
        body_name = f"{arm}_wrist_yaw_link"
        bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return 0.0
        wrench = self._mj_data.cfrc_ext[bid]
        return float(np.linalg.norm(wrench[3:6]))

    def get_physical_scene_state(self) -> Dict[str, float]:
        """Read world object heights, drawer slide, cabinet hinge angle, and pelvis height."""
        if self._mj_model is None or self._mj_data is None:
            return dict(self._mock_state)
        assert mujoco is not None
        state: Dict[str, float] = {}
        pelvis_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        state["pelvis_z_m"] = float(self._mj_data.xpos[pelvis_id, 2]) if pelvis_id >= 0 else 0.79
        for body_name, key in (("mug_01", "mug_z_m"), ("carry_box_01", "carry_box_z_m")):
            bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            state[key] = float(self._mj_data.xpos[bid, 2]) if bid >= 0 else 0.87
        for j_name, key in (
            ("drawer_slide_joint", "drawer_slide_m"),
            ("cabinet_door_hinge", "cabinet_door_rad"),
        ):
            jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            state[key] = float(self._mj_data.qpos[self._mj_model.jnt_qposadr[jid]]) if jid >= 0 else 0.0
        if self.scene_bundle is not None:
            from roboticx_sim_harness.backends.scene_asset_loader import _sanitize_xml_name

            for obj in self.scene_bundle.dynamic_objects:
                bname = f"scene_dyn_{_sanitize_xml_name(obj.object_id)}"
                bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
                state[f"{obj.object_id}_z_m"] = (
                    float(self._mj_data.xpos[bid, 2]) if bid >= 0 else float(obj.pose_xyz[2])
                )
        return state

    def get_dynamic_object_poses(self) -> Dict[str, Dict[str, Any]]:
        """Return world-frame pos/quat for every dynamic object in the loaded SceneAssetBundle."""
        poses: Dict[str, Dict[str, Any]] = {}
        if self.scene_bundle is None:
            return poses
        if self._mj_model is None or self._mj_data is None:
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
        assert mujoco is not None
        from roboticx_sim_harness.backends.scene_asset_loader import _sanitize_xml_name

        for obj in self.scene_bundle.dynamic_objects:
            bname = f"scene_dyn_{_sanitize_xml_name(obj.object_id)}"
            bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                pos = self._mj_data.xpos[bid]
                quat = self._mj_data.xquat[bid]
                poses[obj.object_id] = {
                    "pos_xyz": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "quat_wxyz": [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])],
                }
        return poses

    def get_physical_deltas(self) -> Dict[str, float]:
        cur = self.get_physical_scene_state()
        deltas: Dict[str, float] = {
            "pelvis_z_m": cur["pelvis_z_m"],
            "mug_lifted_m": round(cur["mug_z_m"] - self._initial_state["mug_z_m"], 4),
            "box_lifted_m": round(cur["carry_box_z_m"] - self._initial_state["carry_box_z_m"], 4),
            "drawer_opened_m": round(cur["drawer_slide_m"] - self._initial_state["drawer_slide_m"], 4),
            "door_angle_rad": round(cur["cabinet_door_rad"] - self._initial_state["cabinet_door_rad"], 4),
        }
        cur_poses = self.get_dynamic_object_poses()
        for oid, (init_p, _init_q) in self._initial_dynamic_poses.items():
            cur_z = cur.get(f"{oid}_z_m", float(init_p[2]))
            deltas[f"{oid}_lifted_m"] = round(float(cur_z - init_p[2]), 4)
            if oid in cur_poses:
                p_now = np.asarray(cur_poses[oid]["pos_xyz"], dtype=np.float64)
                deltas[f"{oid}_disp_m"] = round(float(np.linalg.norm(p_now - init_p)), 4)
        return deltas

    def set_mock_deltas(self, **deltas: float) -> None:
        if self._mj_model is not None:
            raise RuntimeError("set_mock_deltas is only available in fallback mode.")
        if "mug_lifted_m" in deltas:
            self._mock_state["mug_z_m"] = self._initial_state["mug_z_m"] + float(deltas["mug_lifted_m"])
        if "box_lifted_m" in deltas:
            self._mock_state["carry_box_z_m"] = self._initial_state["carry_box_z_m"] + float(deltas["box_lifted_m"])
        if "drawer_opened_m" in deltas:
            self._mock_state["drawer_slide_m"] = self._initial_state["drawer_slide_m"] + float(deltas["drawer_opened_m"])
        if "door_angle_rad" in deltas:
            self._mock_state["cabinet_door_rad"] = self._initial_state["cabinet_door_rad"] + float(deltas["door_angle_rad"])

    def capture_frame(
        self, camera_name: str, q_upper: Mapping[str, float]
    ) -> RGBDFrame:
        """Render synchronized RGB-D frame via MuJoCo EGL offscreen renderer or local fallback."""
        if self._mj_model is None or self._mj_data is None:
            return self._fallback_scene.capture_frame(camera_name, q_upper)

        assert mujoco is not None
        for name, adr in self._mj_qpos_adr.items():
            if name in q_upper:
                self._mj_data.qpos[adr] = float(q_upper[name])
        mujoco.mj_forward(self._mj_model, self._mj_data)

        if self._mj_renderer is None:
            self._mj_renderer = mujoco.Renderer(
                self._mj_model, height=self.render_height, width=self.render_width
            )
        self._mj_renderer.update_scene(self._mj_data, camera=camera_name)
        rgb = np.asarray(self._mj_renderer.render(), dtype=np.uint8).copy()
        self._mj_renderer.enable_depth_rendering()
        self._mj_renderer.update_scene(self._mj_data, camera=camera_name)
        depth_m = np.asarray(self._mj_renderer.render(), dtype=np.float64).copy()
        self._mj_renderer.disable_depth_rendering()

        cam = self._extrinsics[camera_name]
        if cam.parent_link == "torso_link":
            T_p_link = compute_torso_transform_pelvis(q_upper)
        elif cam.parent_link == "left_wrist_yaw_link":
            T_p_link = compute_arm_fk_pelvis("left", q_upper)["wrist"]
        else:
            T_p_link = compute_arm_fk_pelvis("right", q_upper)["wrist"]

        scale_x = self.render_width / float(cam.width)
        scale_y = self.render_height / float(cam.height)
        scaled_cam = cam.model_copy(
            update={
                "width": self.render_width,
                "height": self.render_height,
                "fx": cam.fx * scale_x,
                "fy": cam.fy * scale_y,
                "cx": cam.cx * scale_x,
                "cy": cam.cy * scale_y,
            }
        )
        return RGBDFrame(
            camera_name=camera_name,
            parent_link=cam.parent_link,
            extrinsics=scaled_cam,
            T_pelvis_link=T_p_link,
            depth_m=depth_m,
            rgb=rgb,
        )

    def close(self) -> None:
        if self._mj_renderer is not None and hasattr(self._mj_renderer, "close"):
            self._mj_renderer.close()
            self._mj_renderer = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


class PhysicalAndVLMTaskJudge:
    """Hybrid judge checking real physical scene displacements first, then optional VLM fallback."""

    def __init__(
        self,
        sim_env: Any,
        vlm_backend: Optional[S2ReasoningBackend] = None,
    ) -> None:
        self.sim_env = sim_env
        self.vlm_backend = vlm_backend

    def evaluate(
        self,
        task_instruction: str,
        replay_log: EpisodeReplayLog,
        task_id: str = "nl_task",
    ) -> JudgeResult:
        deltas = self.sim_env.get_physical_deltas()
        if deltas["pelvis_z_m"] < 0.65:
            return JudgeResult(
                task_id=task_id,
                success=False,
                score=0.0,
                reason=f"Robot fell (pelvis_z={deltas['pelvis_z_m']:.3f} m < 0.65 m).",
                safety_violations=1,
                reached_goal=False,
            )

        text = task_instruction.lower()
        # Check dynamic scene objects (e.g., ai043_kitchen moka pot / paper bag / active_object_lifted_m)
        best_dyn_key: Optional[str] = None
        best_dyn_lift = 0.0
        for key, val in deltas.items():
            if not key.endswith("_lifted_m") or key in ("mug_lifted_m", "box_lifted_m"):
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if fval > best_dyn_lift:
                best_dyn_lift = fval
                best_dyn_key = key
        if best_dyn_key is not None and best_dyn_lift >= 0.05:
            return JudgeResult(
                task_id=task_id,
                success=True,
                score=1.0,
                reason=f"Dynamic object lifted ({best_dyn_key}={best_dyn_lift:.3f} m >= 0.05 m).",
                reached_goal=True,
            )

        if any(k in text for k in ("mug", "cup", "bottle", "grasp", "lift")):
            ok = deltas.get("mug_lifted_m", 0.0) >= 0.05
            if ok:
                return JudgeResult(
                    task_id=task_id,
                    success=True,
                    score=1.0,
                    reason=f"Mug lifted {deltas['mug_lifted_m']:.3f} m (>= 0.05 m).",
                    reached_goal=True,
                )
        if any(k in text for k in ("drawer", "pull")):
            ok = deltas["drawer_opened_m"] >= 0.08
            if ok:
                return JudgeResult(
                    task_id=task_id,
                    success=True,
                    score=1.0,
                    reason=f"Drawer opened {deltas['drawer_opened_m']:.3f} m (>= 0.08 m).",
                    reached_goal=True,
                )
        if any(k in text for k in ("door", "cabinet", "open")):
            ok = deltas["door_angle_rad"] >= 0.20
            if ok:
                return JudgeResult(
                    task_id=task_id,
                    success=True,
                    score=1.0,
                    reason=f"Cabinet door rotated {deltas['door_angle_rad']:.3f} rad (>= 0.20 rad).",
                    reached_goal=True,
                )
        if any(k in text for k in ("box", "bimanual", "both arms")):
            ok = deltas["box_lifted_m"] >= 0.04
            if ok:
                return JudgeResult(
                    task_id=task_id,
                    success=True,
                    score=1.0,
                    reason=f"Carry box lifted {deltas['box_lifted_m']:.3f} m (>= 0.04 m).",
                    reached_goal=True,
                )

        # Optional VLM-as-a-Judge for arbitrary open-world natural language tasks
        if self.vlm_backend is not None:
            summary = {
                "task": task_instruction,
                "steps_completed": replay_log.steps_completed,
                "physical_deltas": deltas,
                "last_steps": [
                    {"tool": s.tool_name, "status": s.status, "error": s.error_code}
                    for s in replay_log.steps[-5:]
                ],
            }
            resp = self.vlm_backend.generate(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            'Judge if the robot completed the task. Respond strictly with JSON: '
                            '{"success": true/false, "score": 0.0-1.0, "reason": "..."}'
                        ),
                    },
                    {"role": "user", "content": json.dumps(summary)},
                ],
                tools=[],
            )
            try:
                parsed = json.loads(resp.content)
                ok = bool(parsed.get("success", False))
                return JudgeResult(
                    task_id=task_id,
                    success=ok,
                    score=float(parsed.get("score", 1.0 if ok else 0.0)),
                    reason=str(parsed.get("reason", "VLM judge decision.")),
                    reached_goal=ok,
                )
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        return JudgeResult(
            task_id=task_id,
            success=False,
            score=0.0,
            reason=f"Physical goal not reached yet (deltas={deltas}).",
            reached_goal=False,
        )
