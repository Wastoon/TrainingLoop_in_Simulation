"""MuJoCo online physical dry-run gatekeeper with deterministic analytic fallback."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from roboticx_sim_harness.core.g1_specs import (
    ALL_G1_29DOF_JOINTS,
    BASE_BODY_MASS_KG,
    FOREARM_MASS_KG,
    G1JointMapper,
    G1SafetyLimits,
    HAND_MASS_KG,
    LowerBodyIsolationError,
    TORSO_MASS_KG,
    UPPER_ARM_MASS_KG,
    UPPER_BODY_JOINT_NAMES,
    compute_arm_fk_pelvis,
    compute_torso_transform_pelvis,
)
from roboticx_sim_harness.core.schemas import DryRunDiagnostics, ErrorCode
from roboticx_sim_harness.planning.voxel_planner import (
    PlanningScene,
    arm_scene_clearance_m,
)

try:
    import mujoco  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS fallback
    mujoco = None


def _segment_distance(
    p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
) -> float:
    """Closest Euclidean distance between two 3D line segments [p0, p1] and [q0, q1]."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-8

    if D < eps:
        sc = 0.0
        tc = e / c if c > eps else 0.0
    else:
        sc = (b * e - c * d) / D
        tc = (a * e - b * d) / D

    sc = max(0.0, min(1.0, sc))
    tc = max(0.0, min(1.0, tc))
    # Recompute closest points after clamping
    p_closest = p0 + sc * u
    q_closest = q0 + tc * v
    return float(np.linalg.norm(p_closest - q_closest))


def _estimate_com_xy_pelvis(
    q: Mapping[str, float], payload_kg: float = 0.0, payload_arm: str = "right"
) -> np.ndarray:
    """Estimate horizontal CoM offset (x, y) in pelvis frame."""
    T_torso = compute_torso_transform_pelvis(q)
    torso_com = (T_torso @ np.array([0.0, 0.0, 0.18, 1.0]))[:3]
    total_mass = BASE_BODY_MASS_KG + TORSO_MASS_KG
    weighted = TORSO_MASS_KG * torso_com

    for arm in ("left", "right"):
        fk = compute_arm_fk_pelvis(arm, q)  # type: ignore[arg-type]
        s = fk["shoulder"][:3, 3]
        e = fk["elbow"][:3, 3]
        w = fk["wrist"][:3, 3]
        eef = fk["eef"][:3, 3]
        weighted += UPPER_ARM_MASS_KG * (0.5 * (s + e))
        weighted += FOREARM_MASS_KG * (0.5 * (e + w))
        weighted += HAND_MASS_KG * eef
        total_mass += UPPER_ARM_MASS_KG + FOREARM_MASS_KG + HAND_MASS_KG
        if payload_kg > 0.0 and arm == payload_arm:
            weighted += payload_kg * eef
            total_mass += payload_kg

    com = weighted / total_mass
    return com[:2]


class MuJoCoDryRunSandbox:
    """Pre-execution physical validator enforcing G1 safety red lines.

    Uses real ``mujoco`` (``mj_name2id``, ``mj_forward``, ``data.ncon``,
    ``data.qfrc_bias``, ``data.subtree_com``) when installed and an MJCF is supplied;
    falls back to a deterministic analytic kinematic/static physics evaluator locally.
    """

    def __init__(
        self,
        mjcf_path: Optional[Union[str, Path]] = None,
        mapper: Optional[G1JointMapper] = None,
        prefer_mujoco: bool = True,
        scene_bundle: Optional[Any] = None,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.mjcf_path = Path(mjcf_path) if mjcf_path is not None else None
        self._prefer_mujoco = bool(prefer_mujoco)
        self._q_state: Dict[str, float] = {name: 0.0 for name in ALL_G1_29DOF_JOINTS}
        self._mj_model: Any = None
        self._mj_data: Any = None
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._scene_bundle: Optional[Any] = None
        self._bundle_planning_scene: Optional[PlanningScene] = None
        self._dyn_qpos_adr: Dict[str, int] = {}
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None

        if scene_bundle is not None:
            self.load_scene_bundle(scene_bundle)
        elif prefer_mujoco and mujoco is not None and self.mjcf_path and self.mjcf_path.exists():
            self._init_mujoco()

    def load_scene_bundle(
        self,
        bundle: Any,
        dynamic_object_poses: Optional[Mapping[str, Tuple[Any, Any]]] = None,
        include_dynamic_objects: bool = False,
    ) -> PlanningScene:
        """Load a ``SceneAssetBundle`` for pure-collision MuJoCo dry-run and analytic planning."""
        from roboticx_sim_harness.backends.scene_asset_loader import (
            bundle_to_planning_scene,
            compile_merged_mujoco_scene_mjcf,
        )

        self._scene_bundle = bundle
        self._bundle_planning_scene = bundle_to_planning_scene(
            bundle,
            robot_pelvis_world_xyz=bundle.robot_spawn_xyz,
            robot_pelvis_yaw_rad=bundle.robot_spawn_yaw_rad,
            include_dynamic_objects=include_dynamic_objects,
            dynamic_object_poses=dynamic_object_poses,
        )
        if self._prefer_mujoco and mujoco is not None:
            from roboticx_sim_harness.config import get_repo_root

            robot_mjcf = (
                self.mjcf_path
                if self.mjcf_path is not None and self.mjcf_path.exists()
                else get_repo_root() / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"
            )
            if robot_mjcf.exists():
                if self._tmp_dir is None:
                    self._tmp_dir = tempfile.TemporaryDirectory(prefix="mj_sandbox_scene_")
                merged_path = Path(self._tmp_dir.name) / f"{bundle.scene_id}_merged.xml"
                compile_merged_mujoco_scene_mjcf(
                    robot_mjcf_path=robot_mjcf,
                    bundle=bundle,
                    output_path=merged_path,
                    include_dynamic_objects=True,
                    dynamic_object_poses=dynamic_object_poses,
                )
                self._init_mujoco(override_xml_path=merged_path)
        return self._bundle_planning_scene

    def sync_dynamic_objects(
        self,
        poses: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Synchronize dynamic object freejoint poses from Genesis/real perception."""
        from roboticx_sim_harness.backends.scene_asset_loader import (
            _sanitize_xml_name,
            bundle_to_planning_scene,
        )

        if self._mj_model is not None and self._mj_data is not None:
            for oid, pose_info in poses.items():
                pos = pose_info.get("pos_xyz") or pose_info.get("pos")
                quat = pose_info.get("quat_wxyz") or pose_info.get("quat")
                if pos is None or quat is None:
                    continue
                sanitized = _sanitize_xml_name(oid)
                adr = self._dyn_qpos_adr.get(sanitized)
                if adr is None:
                    jname = f"scene_dyn_{sanitized}_freejoint"
                    jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                    if jid >= 0:
                        adr = int(self._mj_model.jnt_qposadr[jid])
                        self._dyn_qpos_adr[sanitized] = adr
                if adr is not None:
                    self._mj_data.qpos[adr : adr + 3] = [float(pos[0]), float(pos[1]), float(pos[2])]
                    self._mj_data.qpos[adr + 3 : adr + 7] = [
                        float(quat[0]),
                        float(quat[1]),
                        float(quat[2]),
                        float(quat[3]),
                    ]
            mujoco.mj_forward(self._mj_model, self._mj_data)

        if self._scene_bundle is not None:
            override_map = {
                oid: (p.get("pos_xyz") or p.get("pos"), p.get("quat_wxyz") or p.get("quat"))
                for oid, p in poses.items()
                if (p.get("pos_xyz") or p.get("pos")) is not None
                and (p.get("quat_wxyz") or p.get("quat")) is not None
            }
            self._bundle_planning_scene = bundle_to_planning_scene(
                self._scene_bundle,
                robot_pelvis_world_xyz=self._scene_bundle.robot_spawn_xyz,
                robot_pelvis_yaw_rad=self._scene_bundle.robot_spawn_yaw_rad,
                include_dynamic_objects=False,
                dynamic_object_poses=override_map,
            )

    def _init_mujoco(self, override_xml_path: Optional[Path] = None) -> None:
        xml_path = override_xml_path if override_xml_path is not None else self.mjcf_path
        assert mujoco is not None and xml_path is not None
        self._mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._mj_data = mujoco.MjData(self._mj_model)
        self._mj_qpos_adr.clear()
        self._mj_dof_adr.clear()
        self._dyn_qpos_adr.clear()
        for name in ALL_G1_29DOF_JOINTS:
            jid = mujoco.mj_name2id(
                self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            if jid >= 0:
                self._mj_qpos_adr[name] = int(self._mj_model.jnt_qposadr[jid])
                self._mj_dof_adr[name] = int(self._mj_model.jnt_dofadr[jid])

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    @property
    def backend_name(self) -> str:
        return "mujoco" if self._mj_model is not None else "analytic_fallback"

    def sync_from_real(self, lowstate: Mapping[str, Any]) -> None:
        """Synchronize sandbox joint state from a ``UnitreeDDSBridge.get_lowstate()`` dict."""
        q_map = lowstate.get("q") or lowstate.get("upper_body_q") or {}
        for name, val in q_map.items():
            if name in self._q_state:
                self._q_state[name] = float(val)
        if self._mj_model is not None and self._mj_data is not None:
            for name, adr in self._mj_qpos_adr.items():
                self._mj_data.qpos[adr] = self._q_state[name]
            mujoco.mj_forward(self._mj_model, self._mj_data)

    def _check_analytic_pose(
        self,
        q_full: Dict[str, float],
        payload_kg: float,
        payload_arm: str,
    ) -> Tuple[bool, float, float, Optional[str], float, float, List[str]]:
        """Return (collision, min_clearance, max_torque_ratio, max_tau_joint, com_offset, max_reach, violated_joints)."""
        violated_joints: List[str] = []
        for name in UPPER_BODY_JOINT_NAMES:
            spec = self.mapper.specs[name]
            val = q_full[name]
            if val < spec.q_min - 1e-6 or val > spec.q_max + 1e-6:
                violated_joints.append(name)

        fk_left = compute_arm_fk_pelvis("left", q_full)
        fk_right = compute_arm_fk_pelvis("right", q_full)

        # Arm reach check (distance from shoulder origin to EEF)
        reach_left = float(np.linalg.norm(fk_left["eef"][:3, 3] - fk_left["shoulder"][:3, 3]))
        reach_right = float(np.linalg.norm(fk_right["eef"][:3, 3] - fk_right["shoulder"][:3, 3]))
        max_reach = max(reach_left, reach_right)

        # Self-collision clearance checks (forearm-to-forearm, hand-to-hand, forearm-to-torso)
        d_forearms = _segment_distance(
            fk_left["elbow"][:3, 3],
            fk_left["eef"][:3, 3],
            fk_right["elbow"][:3, 3],
            fk_right["eef"][:3, 3],
        )
        T_torso = fk_left["torso"]
        torso_p0 = (T_torso @ np.array([0.0, 0.0, 0.02, 1.0]))[:3]
        torso_p1 = (T_torso @ np.array([0.0, 0.0, 0.30, 1.0]))[:3]
        d_left_torso = _segment_distance(
            fk_left["elbow"][:3, 3], fk_left["eef"][:3, 3], torso_p0, torso_p1
        )
        d_right_torso = _segment_distance(
            fk_right["elbow"][:3, 3], fk_right["eef"][:3, 3], torso_p0, torso_p1
        )
        # Subtract approximate capsule radii (torso ~0.09 m, arm ~0.03 m)
        clearance_arms = d_forearms - 0.06
        clearance_torso = min(d_left_torso, d_right_torso) - 0.10
        min_clearance = min(clearance_arms, clearance_torso)
        self_collision = min_clearance < G1SafetyLimits.MIN_SELF_COLLISION_DISTANCE_M

        # Static gravity + payload torque ratio estimation
        g = 9.81
        max_tau_ratio = 0.0
        max_tau_joint: Optional[str] = None
        for arm, fk in (("left", fk_left), ("right", fk_right)):
            s = fk["shoulder"][:3, 3]
            e = fk["elbow"][:3, 3]
            w = fk["wrist"][:3, 3]
            eef = fk["eef"][:3, 3]
            eff_payload = payload_kg if arm == payload_arm else 0.0
            # Horizontal lever arm about shoulder for gravity torque
            lever_upper = float(np.linalg.norm((0.5 * (s + e) - s)[:2]))
            lever_fore = float(np.linalg.norm((0.5 * (e + w) - s)[:2]))
            lever_hand = float(np.linalg.norm((eef - s)[:2]))
            tau_sh = g * (
                UPPER_ARM_MASS_KG * lever_upper
                + FOREARM_MASS_KG * lever_fore
                + (HAND_MASS_KG + eff_payload) * lever_hand
            )
            # Enforce payload torque scaling even near zero lever arm (gripper/wrist rating)
            lever_wrist = float(np.linalg.norm((eef - w)[:2]))
            tau_wrist = g * (HAND_MASS_KG + eff_payload) * max(lever_wrist, 0.04)
            # Excess payload beyond G1 2.0 kg rated spec elevates shoulder/wrist ratio sharply
            if eff_payload > G1SafetyLimits.MAX_SINGLE_ARM_PAYLOAD_KG:
                overload_factor = eff_payload / G1SafetyLimits.MAX_SINGLE_ARM_PAYLOAD_KG
                tau_sh = max(tau_sh, 25.0 * 0.95 * overload_factor)

            sh_name = f"{arm}_shoulder_pitch_joint"
            wr_name = f"{arm}_wrist_pitch_joint"
            sh_ratio = tau_sh / self.mapper.specs[sh_name].torque_limit_nm
            wr_ratio = tau_wrist / self.mapper.specs[wr_name].torque_limit_nm
            if sh_ratio > max_tau_ratio:
                max_tau_ratio = sh_ratio
                max_tau_joint = sh_name
            if wr_ratio > max_tau_ratio:
                max_tau_ratio = wr_ratio
                max_tau_joint = wr_name

        # CoM horizontal offset in pelvis frame
        com_xy = _estimate_com_xy_pelvis(q_full, payload_kg=payload_kg, payload_arm=payload_arm)
        com_offset = float(np.linalg.norm(com_xy))
        return (
            self_collision,
            min_clearance,
            max_tau_ratio,
            max_tau_joint,
            com_offset,
            max_reach,
            violated_joints,
        )

    def dry_run_waypoints(
        self,
        waypoints: List[Dict[str, float]],
        payload_kg: float = 0.0,
        payload_arm: str = "right",
        scene: Optional[PlanningScene] = None,
    ) -> DryRunDiagnostics:
        """Validate a sequence of upper-body joint waypoints before execution."""
        if not waypoints:
            return DryRunDiagnostics(
                passed=False,
                error_code=ErrorCode.INVALID_ARGUMENT,
                message="Empty waypoint list supplied to sim_dry_run.",
                backend_used=self.backend_name,
            )

        worst_clearance = float("inf")
        worst_torque_ratio = 0.0
        worst_torque_joint: Optional[str] = None
        worst_com_offset = 0.0
        worst_reach = 0.0
        all_violated: List[str] = []
        any_collision = False
        any_scene_collision = False
        active_scene = scene if scene is not None else self._bundle_planning_scene

        for idx, wp in enumerate(waypoints):
            try:
                validated = self.mapper.validate_upper_body_dict(wp)
            except LowerBodyIsolationError as exc:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.LOWER_BODY_ISOLATION_VIOLATION,
                    message=str(exc),
                    backend_used=self.backend_name,
                )
            except KeyError as exc:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=str(exc),
                    backend_used=self.backend_name,
                )

            q_full = dict(self._q_state)
            q_full.update(validated)

            # Real MuJoCo physics evaluation when available
            if self._mj_model is not None and self._mj_data is not None:
                for name, adr in self._mj_qpos_adr.items():
                    self._mj_data.qpos[adr] = q_full[name]
                mujoco.mj_forward(self._mj_model, self._mj_data)
                ignored_pairs = {
                    frozenset(("pelvis_geom", "torso_geom")),
                    frozenset(("left_upper_arm_geom", "torso_geom")),
                    frozenset(("right_upper_arm_geom", "torso_geom")),
                    frozenset(("left_hand_geom", "left_forearm_geom")),
                    frozenset(("right_hand_geom", "right_forearm_geom")),
                    frozenset(("left_shin_geom", "left_foot_geom")),
                    frozenset(("right_shin_geom", "right_foot_geom")),
                }
                for c_idx in range(int(self._mj_data.ncon)):
                    con = self._mj_data.contact[c_idx]
                    g1 = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                    g2 = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                    if "floor" in (g1, g2) or frozenset((g1, g2)) in ignored_pairs:
                        continue
                    # Ignore resting forearm-torso contact when shoulder is hanging straight down
                    if (
                        frozenset((g1, g2)) in (
                            frozenset(("left_forearm_geom", "torso_geom")),
                            frozenset(("right_forearm_geom", "torso_geom")),
                        )
                        and float(con.dist) > -0.015
                    ):
                        continue
                    if float(con.dist) < -0.005:
                        is_scene_geom = g1.startswith(("scene_static_box_", "scene_dyn_")) or g2.startswith(
                            ("scene_static_box_", "scene_dyn_")
                        )
                        if is_scene_geom:
                            any_scene_collision = True
                        else:
                            any_collision = True
                        worst_clearance = min(worst_clearance, float(con.dist))
                for name, d_adr in self._mj_dof_adr.items():
                    if name not in UPPER_BODY_JOINT_NAMES:
                        continue
                    ratio = abs(float(self._mj_data.qfrc_bias[d_adr])) / self.mapper.specs[name].torque_limit_nm
                    if ratio > worst_torque_ratio:
                        worst_torque_ratio = ratio
                        worst_torque_joint = name
                com = self._mj_data.subtree_com[0]
                pelvis_pos = self._mj_data.qpos[:2]
                com_off = float(math.hypot(com[0] - pelvis_pos[0], com[1] - pelvis_pos[1]))
                worst_com_offset = max(worst_com_offset, com_off)

            # Always run analytic reach/limit/payload check alongside MuJoCo
            (
                collision,
                clearance,
                tau_ratio,
                tau_joint,
                com_offset,
                max_reach,
                violated,
            ) = self._check_analytic_pose(q_full, payload_kg=payload_kg, payload_arm=payload_arm)

            any_collision = any_collision or collision
            worst_clearance = min(worst_clearance, clearance)
            if tau_ratio > worst_torque_ratio:
                worst_torque_ratio = tau_ratio
                worst_torque_joint = tau_joint
            worst_com_offset = max(worst_com_offset, com_offset)
            worst_reach = max(worst_reach, max_reach)
            for j in violated:
                if j not in all_violated:
                    all_violated.append(j)

            if all_violated:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=f"Joint limit exceeded at waypoint {idx}: {all_violated}",
                    backend_used=self.backend_name,
                    self_collision_detected=any_collision,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                    violated_joints=all_violated,
                )

            if worst_reach > G1SafetyLimits.MAX_ARM_REACH_M + 1e-3:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=(
                        f"Arm reach {worst_reach:.3f} m exceeds G1 limit "
                        f"{G1SafetyLimits.MAX_ARM_REACH_M:.2f} m."
                    ),
                    backend_used=self.backend_name,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                )

            if any_collision:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.SELF_COLLISION,
                    message=(
                        f"Self-collision risk detected at waypoint {idx} "
                        f"(min clearance {worst_clearance:.3f} m)."
                    ),
                    backend_used=self.backend_name,
                    self_collision_detected=True,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                )

            if any_scene_collision:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.SCENE_COLLISION,
                    message=(
                        f"MuJoCo scene collider contact detected at waypoint {idx} "
                        f"(min clearance {worst_clearance:.3f} m)."
                    ),
                    backend_used=self.backend_name,
                    scene_collision_detected=True,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                )

            if active_scene is not None and not active_scene.is_empty():
                cl_left = arm_scene_clearance_m("left", validated, q_full, active_scene)
                cl_right = arm_scene_clearance_m("right", validated, q_full, active_scene)
                scene_cl = min(cl_left, cl_right)
                worst_clearance = min(worst_clearance, scene_cl)
                if scene_cl < 0.0:
                    return DryRunDiagnostics(
                        passed=False,
                        error_code=ErrorCode.SCENE_COLLISION,
                        message=(
                            f"Scene obstacle collision detected at waypoint {idx} "
                            f"(clearance {scene_cl:.3f} m)."
                        ),
                        backend_used=self.backend_name,
                        scene_collision_detected=True,
                        min_clearance_m=round(worst_clearance, 4),
                        max_torque_ratio=round(worst_torque_ratio, 4),
                        max_torque_joint=worst_torque_joint,
                        max_com_offset_m=round(worst_com_offset, 4),
                        max_arm_reach_m=round(worst_reach, 4),
                    )

            if worst_torque_ratio > G1SafetyLimits.MAX_TORQUE_RATIO:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.TORQUE_LIMIT_EXCEEDED,
                    message=(
                        f"Torque ratio {worst_torque_ratio:.3f} on {worst_torque_joint} "
                        f"exceeds limit {G1SafetyLimits.MAX_TORQUE_RATIO:.2f} "
                        f"(payload={payload_kg:.2f} kg)."
                    ),
                    backend_used=self.backend_name,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                )

            if worst_com_offset > G1SafetyLimits.MAX_COM_HORIZONTAL_OFFSET_M:
                return DryRunDiagnostics(
                    passed=False,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=(
                        f"CoM horizontal offset {worst_com_offset:.3f} m exceeds "
                        f"limit {G1SafetyLimits.MAX_COM_HORIZONTAL_OFFSET_M:.2f} m."
                    ),
                    backend_used=self.backend_name,
                    min_clearance_m=round(worst_clearance, 4),
                    max_torque_ratio=round(worst_torque_ratio, 4),
                    max_torque_joint=worst_torque_joint,
                    max_com_offset_m=round(worst_com_offset, 4),
                    max_arm_reach_m=round(worst_reach, 4),
                )

        return DryRunDiagnostics(
            passed=True,
            error_code=ErrorCode.NONE,
            message="All dry-run safety checks passed.",
            backend_used=self.backend_name,
            self_collision_detected=False,
            min_clearance_m=round(worst_clearance, 4),
            max_torque_ratio=round(worst_torque_ratio, 4),
            max_torque_joint=worst_torque_joint,
            max_com_offset_m=round(worst_com_offset, 4),
            max_arm_reach_m=round(worst_reach, 4),
        )
