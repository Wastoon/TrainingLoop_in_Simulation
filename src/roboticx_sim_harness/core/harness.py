"""Layer 2 G1HarnessAPI exposing all 16 atomic primitives with mandatory dry-run gating."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.backends.mujoco_sandbox import (
    MuJoCoDryRunSandbox,
    _estimate_com_xy_pelvis,
)
from roboticx_sim_harness.core.g1_specs import (
    ArmName,
    G1JointMapper,
    G1SafetyLimits,
    WAIST_JOINT_NAMES,
    compute_arm_fk_pelvis,
)
from roboticx_sim_harness.core.perception_stub import (
    PerceptionProvider,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.s1_registry import MockReachS1Skill, S1SkillRegistry
from roboticx_sim_harness.core.schemas import (
    DryRunDiagnostics,
    ErrorCode,
    ExecutionStatus,
    HandPreset,
    Pose6D,
    PrimitiveTrace,
    ProprioceptionSummary,
    TraceHistoryWindow,
)
from roboticx_sim_harness.planning.pink_ik import (
    FastAnalytic7DOFIKSolver,
    IKSolver,
    create_ik_solver,
)
from roboticx_sim_harness.planning.trajectories import (
    generate_arc_cartesian_poses,
    generate_linear_cartesian_poses,
    synchronize_bimanual_waypoints,
)
from roboticx_sim_harness.planning.voxel_planner import (
    PlanningScene,
    VoxelCollisionAvoidancePlanner,
    create_motion_planner,
)

# Canonical 16 atomic MCP tool primitives
ATOMIC_PRIMITIVE_NAMES: Tuple[str, ...] = (
    # Perception & active vision (4)
    "scan_environment",
    "locate_object_3d",
    "detect_affordance",
    "move_arm_to_inspect",
    # Locomotion & stance (3)
    "navigate_to_object",
    "walk_relative",
    "adjust_torso",
    # Spatial & contact manipulation (4)
    "move_eef",
    "move_along_axis",
    "follow_arc_motion",
    "move_bimanual_sync",
    # End effector (2)
    "set_hand",
    "release_and_retract",
    # Learned policy & sim gating (3)
    "run_s1_skill",
    "sim_dry_run",
    "get_robot_state",
)

# Backward-compatible Phase 0 alias
AnalyticArmIKSolver = FastAnalytic7DOFIKSolver


def _interpolate_waypoints(
    start_q: Mapping[str, float],
    goal_q: Mapping[str, float],
    steps: int = 8,
) -> List[Dict[str, float]]:
    waypoints: List[Dict[str, float]] = []
    for idx in range(1, steps + 1):
        alpha = idx / steps
        wp = {
            name: float(start_q.get(name, 0.0))
            + alpha * (float(goal_q[name]) - float(start_q.get(name, 0.0)))
            for name in goal_q
        }
        waypoints.append(wp)
    return waypoints


class G1HarnessAPI:
    """Core embodied Harness API implementing all 16 atomic primitives & safety gating."""

    def __init__(
        self,
        dds_bridge: Optional[UnitreeDDSBridge] = None,
        sandbox: Optional[MuJoCoDryRunSandbox] = None,
        ik_solver: Optional[IKSolver] = None,
        motion_planner: Optional[VoxelCollisionAvoidancePlanner] = None,
        perception_provider: Optional[PerceptionProvider] = None,
        s1_registry: Optional[S1SkillRegistry] = None,
        planning_scene: Optional[PlanningScene] = None,
        mapper: Optional[G1JointMapper] = None,
        max_history_image_steps: int = G1SafetyLimits.MAX_HISTORY_IMAGE_STEPS,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.dds_bridge = dds_bridge or UnitreeDDSBridge(mode="mock", mapper=self.mapper)
        self.sandbox = sandbox or MuJoCoDryRunSandbox(mapper=self.mapper)
        self.ik_solver: IKSolver = ik_solver or create_ik_solver(mapper=self.mapper)
        self.motion_planner = motion_planner or create_motion_planner(
            mapper=self.mapper, ik_solver=self.ik_solver
        )
        self.perception_provider: PerceptionProvider = (
            perception_provider or SimScenePerceptionProvider()
        )
        if s1_registry is None:
            s1_registry = S1SkillRegistry()
            s1_registry.register(MockReachS1Skill())
        self.s1_registry = s1_registry
        self.planning_scene = planning_scene or PlanningScene()
        self.history = TraceHistoryWindow(max_image_steps=max_history_image_steps)
        self._step_counter: int = 0

    def _next_step_index(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _record(self, trace: PrimitiveTrace) -> PrimitiveTrace:
        self.history.append(trace)
        return trace

    def _resolve_target_pose(
        self,
        target_pose: Pose6D,
        frame: str,
        object_poses: Optional[Mapping[str, Pose6D]],
    ) -> Tuple[Optional[Pose6D], Optional[str]]:
        if frame == "pelvis":
            return target_pose, None
        if frame.startswith("object:"):
            obj_id = frame.split(":", 1)[1]
            if object_poses and obj_id in object_poses:
                T_p_obj = object_poses[obj_id].to_matrix()
                return Pose6D.from_matrix(T_p_obj @ target_pose.to_matrix()), None
            # Fallback lookup from perception provider
            det = self.perception_provider.locate_object_3d(obj_id)
            if det is not None:
                T_p_obj = det.pose_pelvis.to_matrix()
                return Pose6D.from_matrix(T_p_obj @ target_pose.to_matrix()), None
            return None, f"Object frame {frame!r} not found in object_poses or scene."
        return None, f"Unsupported frame {frame!r}; use 'pelvis' or 'object:<id>'."

    # ------------------------------------------------------------------
    # Group 5: Learned policy & sim gating (3)
    # ------------------------------------------------------------------
    def get_robot_state(self) -> ProprioceptionSummary:
        lowstate = self.dds_bridge.get_lowstate()
        q_upper = dict(lowstate["upper_body_q"])
        com_xy = _estimate_com_xy_pelvis(q_upper)
        left_eef = Pose6D.from_matrix(compute_arm_fk_pelvis("left", q_upper)["eef"])
        right_eef = Pose6D.from_matrix(compute_arm_fk_pelvis("right", q_upper)["eef"])
        return ProprioceptionSummary(
            timestamp_s=lowstate["timestamp_s"],
            upper_body_q=q_upper,
            upper_body_dq=dict(lowstate["upper_body_dq"]),
            upper_body_tau=dict(lowstate["upper_body_tau"]),
            arm_sdk_weight=float(lowstate["arm_sdk_weight"]),
            s0_wbc_active=bool(lowstate["s0_wbc_active"]),
            pelvis_rpy=tuple(lowstate["pelvis_rpy"]),
            com_offset_xy_m=(float(com_xy[0]), float(com_xy[1])),
            left_eef_pose_pelvis=left_eef,
            right_eef_pose_pelvis=right_eef,
            base_pose_2d=tuple(lowstate.get("base_pose_2d", (0.0, 0.0, 0.0))),
            torso_height_delta_m=float(lowstate.get("torso_height_delta_m", 0.0)),
            hand_states=dict(lowstate.get("hand_states", {})),
        )

    def sim_dry_run(
        self,
        waypoints: List[Dict[str, float]],
        payload_kg: float = 0.0,
        payload_arm: str = "right",
        scene: Optional[PlanningScene] = None,
    ) -> DryRunDiagnostics:
        lowstate = self.dds_bridge.get_lowstate()
        self.sandbox.sync_from_real(lowstate)
        active_scene = scene if scene is not None else self.planning_scene
        return self.sandbox.dry_run_waypoints(
            waypoints=waypoints,
            payload_kg=payload_kg,
            payload_arm=payload_arm,
            scene=active_scene if (active_scene and not active_scene.is_empty()) else None,
        )

    def run_s1_skill(
        self,
        skill_name: str,
        target_object_id: Optional[str] = None,
        max_duration_s: float = 5.0,
        monitor_hz: float = 5.0,
        payload_kg: float = 0.0,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        skill = self.s1_registry.get(skill_name)
        if skill is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="run_s1_skill",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=f"S1 skill {skill_name!r} is not registered.",
                    duration_s=time.time() - t0,
                    arguments={"skill_name": skill_name, "target_object_id": target_object_id},
                )
            )

        context: Dict[str, Any] = {"target_object_id": target_object_id}
        skill.reset(context)

        # Optional direct physics executor callback (e.g., DexGraspV7PickLiftSkill)
        exec_fn = getattr(skill, "executor_fn", None)
        if callable(exec_fn):
            exec_res = exec_fn(context)
            final_state = self.get_robot_state()
            ok = bool(exec_res.get("succeeded", False))
            fail_code_str = str(exec_res.get("failure_code") or "")
            if ok:
                err_code = ErrorCode.NONE
            elif "UNREACHABLE" in fail_code_str or "FELL" in fail_code_str:
                err_code = ErrorCode.WORKSPACE_OR_COM_LIMIT
            elif "SLIPPED" in fail_code_str:
                err_code = ErrorCode.FORCE_GUARD_TRIGGERED
            else:
                err_code = ErrorCode.BACKEND_UNAVAILABLE
            lift_cm = float(exec_res.get("pure_physics_lift_cm", 0.0))
            metrics: Dict[str, float] = {
                "pure_physics_lift_cm": lift_cm,
                "hand_contacts": float(exec_res.get("hand_contacts", 0)),
                "contact_force_n": float(exec_res.get("contact_force_n", 0.0)),
                "attempts_used": float(exec_res.get("attempts_used", 0)),
                "done": 1.0 if ok else 0.0,
            }
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="run_s1_skill",
                    status=ExecutionStatus.SUCCESS if ok else ExecutionStatus.FAILED,
                    error_code=err_code,
                    message=(
                        f"Executed live S1 skill {skill_name!r} v{getattr(skill, 'version', '0.0.0')} "
                        f"(succeeded={ok}, lift={lift_cm:+.2f} cm, attempts={exec_res.get('attempts_used', 0)})."
                    ),
                    duration_s=time.time() - t0,
                    arguments={
                        "skill_name": skill_name,
                        "skill_version": getattr(skill, "version", "0.0.0"),
                        "target_object_id": target_object_id,
                        "exec_result": exec_res,
                    },
                    proprioception=final_state,
                    metrics=metrics,
                )
            )

        dt_tick = 1.0 / max(1.0, float(monitor_hz))
        max_ticks = max(1, int(math.ceil(max_duration_s * max(1.0, float(monitor_hz)))))
        ticks_executed = 0

        for _ in range(max_ticks):
            state = self.get_robot_state()
            obs = {
                "upper_body_q": state.upper_body_q,
                "upper_body_dq": state.upper_body_dq,
                "base_pose_2d": state.base_pose_2d,
                "target_object_id": target_object_id,
            }
            if skill.is_done(obs):
                break
            action_delta = skill.predict_action(obs)
            q_goal = dict(state.upper_body_q)
            q_goal.update(action_delta)
            dry_run = self.sim_dry_run([q_goal], payload_kg=payload_kg)
            if not dry_run.passed:
                return self._record(
                    PrimitiveTrace(
                        step_index=step_idx,
                        primitive_name="run_s1_skill",
                        status=ExecutionStatus.BLOCKED,
                        error_code=dry_run.error_code,
                        message=f"S1 skill {skill_name!r} halted by dry-run gate: {dry_run.message}",
                        duration_s=time.time() - t0,
                        arguments={"skill_name": skill_name, "ticks_executed": ticks_executed},
                        proprioception=state,
                        dry_run=dry_run,
                    )
                )
            self.dds_bridge.step_upper_body_waypoint(q_goal, dt_s=min(dt_tick, 0.05), substeps=20)
            ticks_executed += 1

        final_state = self.get_robot_state()
        done = skill.is_done({"upper_body_q": final_state.upper_body_q})
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="run_s1_skill",
                status=ExecutionStatus.SUCCESS if done else ExecutionStatus.PARTIAL,
                error_code=ErrorCode.NONE,
                message=(
                    f"Executed S1 skill {skill_name!r} v{getattr(skill, 'version', '0.0.0')} "
                    f"for {ticks_executed} ticks (done={done})."
                ),
                duration_s=time.time() - t0,
                arguments={
                    "skill_name": skill_name,
                    "skill_version": getattr(skill, "version", "0.0.0"),
                    "target_object_id": target_object_id,
                },
                proprioception=final_state,
                metrics={"ticks_executed": float(ticks_executed), "done": 1.0 if done else 0.0},
            )
        )

    # ------------------------------------------------------------------
    # Group 1: Perception & active vision (4)
    # ------------------------------------------------------------------
    def scan_environment(
        self,
        camera_ids: Optional[Sequence[str]] = None,
        include_pointcloud: bool = False,
        images: Optional[Mapping[str, str]] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        detections = self.perception_provider.scan_environment(
            camera_ids=camera_ids, include_pointcloud=include_pointcloud
        )
        state = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="scan_environment",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"Scanned environment; detected {len(detections)} objects.",
                duration_s=time.time() - t0,
                arguments={
                    "camera_ids": list(camera_ids) if camera_ids else ["head_rgbd"],
                    "include_pointcloud": include_pointcloud,
                    "detections": [d.model_dump(mode="json") for d in detections],
                },
                proprioception=state,
                metrics={"object_count": float(len(detections))},
                images=dict(images or {}),
            )
        )

    def locate_object_3d(
        self,
        object_query: str,
        prefer_cameras: Optional[Sequence[str]] = None,
        images: Optional[Mapping[str, str]] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        det = self.perception_provider.locate_object_3d(
            object_query=object_query, prefer_cameras=prefer_cameras
        )
        state = self.get_robot_state()
        if det is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="locate_object_3d",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Object matching {object_query!r} not found in current view.",
                    duration_s=time.time() - t0,
                    arguments={"object_query": object_query},
                    proprioception=state,
                    images=dict(images or {}),
                )
            )
        diag = det.diagnostics
        high_risk = diag.occlusion_ratio > 0.50 or diag.pose_uncertainty_m > 0.03
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="locate_object_3d",
                status=ExecutionStatus.PARTIAL if high_risk else ExecutionStatus.SUCCESS,
                error_code=(
                    ErrorCode.VISUAL_OCCLUSION_AND_TILT_RISK if high_risk else ErrorCode.NONE
                ),
                message=(
                    f"Located {det.object_id!r} (occlusion={diag.occlusion_ratio:.2f}, "
                    f"uncertainty={diag.pose_uncertainty_m:.3f} m)."
                ),
                duration_s=time.time() - t0,
                arguments={
                    "object_query": object_query,
                    "detection": det.model_dump(mode="json"),
                },
                proprioception=state,
                perception=diag,
                metrics={
                    "occlusion_ratio": diag.occlusion_ratio,
                    "pose_uncertainty_m": diag.pose_uncertainty_m,
                    "confidence": det.confidence,
                },
                images=dict(images or {}),
            )
        )

    def detect_affordance(
        self,
        object_id: str,
        task_hint: str = "grasp",
        images: Optional[Mapping[str, str]] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        result = self.perception_provider.detect_affordance(
            object_id=object_id, task_hint=task_hint
        )
        state = self.get_robot_state()
        if result is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="detect_affordance",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Object {object_id!r} not found for affordance detection.",
                    duration_s=time.time() - t0,
                    arguments={"object_id": object_id, "task_hint": task_hint},
                    proprioception=state,
                    images=dict(images or {}),
                )
            )
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="detect_affordance",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"Detected {len(result.candidates)} affordance candidates for {object_id!r}.",
                duration_s=time.time() - t0,
                arguments={
                    "object_id": object_id,
                    "task_hint": task_hint,
                    "affordance": result.model_dump(mode="json"),
                },
                proprioception=state,
                metrics={"candidate_count": float(len(result.candidates))},
                images=dict(images or {}),
            )
        )

    def move_arm_to_inspect(
        self,
        arm: ArmName,
        target_point_pelvis: List[float],
        distance_m: float = 0.28,
        elevation_deg: float = 25.0,
        azimuth_deg: float = 0.0,
        duration_s: float = 1.5,
        avoid_obstacles: bool = True,
        images: Optional[Mapping[str, str]] = None,
    ) -> PrimitiveTrace:
        target = np.array(target_point_pelvis, dtype=np.float64)
        el = math.radians(elevation_deg)
        az = math.radians(azimuth_deg)
        offset = np.array(
            [
                -distance_m * math.cos(el) * math.cos(az),
                distance_m * math.cos(el) * math.sin(az),
                distance_m * math.sin(el),
            ],
            dtype=np.float64,
        )
        cam_pos = target + offset
        look_dir = target - cam_pos
        norm = float(np.linalg.norm(look_dir))
        if norm < 1e-6:
            look_unit = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            look_unit = look_dir / norm

        # Construct right-handed wrist frame whose -Z axis (+Z_cv optical axis) aims at target
        z_wrist = -look_unit
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(z_wrist, world_up))) > 0.95:
            world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        y_wrist = np.cross(z_wrist, world_up)
        y_wrist = y_wrist / max(float(np.linalg.norm(y_wrist)), 1e-9)
        x_wrist = np.cross(y_wrist, z_wrist)
        x_wrist = x_wrist / max(float(np.linalg.norm(x_wrist)), 1e-9)

        T_wrist = np.eye(4, dtype=np.float64)
        T_wrist[:3, 0] = x_wrist
        T_wrist[:3, 1] = y_wrist
        T_wrist[:3, 2] = z_wrist
        T_wrist[:3, 3] = cam_pos
        pose = Pose6D.from_matrix(T_wrist)

        trace = self.move_eef(
            arm=arm,
            target_pose=pose,
            frame="pelvis",
            duration_s=duration_s,
            avoid_obstacles=avoid_obstacles,
            match_orientation=True,
            images=images,
        )
        trace.primitive_name = "move_arm_to_inspect"
        return trace

    # ------------------------------------------------------------------
    # Group 2: Locomotion & stance (3, delegated to S0 WBC + waist)
    # ------------------------------------------------------------------
    def walk_relative(
        self,
        dx_m: float,
        dy_m: float,
        dyaw_rad: float = 0.0,
        max_linear_speed_mps: float = 0.4,
        max_yaw_speed_rps: float = 0.5,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        try:
            nav_res = self.dds_bridge.walk_relative_s0(
                dx_m=dx_m,
                dy_m=dy_m,
                dyaw_rad=dyaw_rad,
                max_linear_speed_mps=max_linear_speed_mps,
                max_yaw_speed_rps=max_yaw_speed_rps,
            )
        except ValueError as exc:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="walk_relative",
                    status=ExecutionStatus.BLOCKED,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=str(exc),
                    duration_s=time.time() - t0,
                    arguments={"dx_m": dx_m, "dy_m": dy_m, "dyaw_rad": dyaw_rad},
                )
            )
        state = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="walk_relative",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"S0 WBC walked relative ({dx_m:.2f}, {dy_m:.2f}, {dyaw_rad:.2f} rad).",
                duration_s=time.time() - t0,
                arguments={"dx_m": dx_m, "dy_m": dy_m, "dyaw_rad": dyaw_rad},
                proprioception=state,
                metrics=nav_res,
            )
        )

    def navigate_to_object(
        self,
        object_id: str,
        stand_distance_m: float = 0.35,
        approach_yaw_rad: Optional[float] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        det = self.perception_provider.locate_object_3d(object_id)
        if det is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="navigate_to_object",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Cannot navigate to unknown object {object_id!r}.",
                    duration_s=time.time() - t0,
                    arguments={"object_id": object_id},
                )
            )
        dx = float(det.pose_pelvis.x - stand_distance_m)
        dy = float(det.pose_pelvis.y)
        dyaw = (
            float(approach_yaw_rad)
            if approach_yaw_rad is not None
            else math.atan2(det.pose_pelvis.y, max(det.pose_pelvis.x, 1e-3))
        )
        walk_trace = self.walk_relative(dx_m=dx, dy_m=dy, dyaw_rad=dyaw)
        walk_trace.primitive_name = "navigate_to_object"
        walk_trace.arguments["object_id"] = object_id
        walk_trace.arguments["stand_distance_m"] = stand_distance_m
        return walk_trace

    def adjust_torso(
        self,
        waist_yaw_rad: float = 0.0,
        waist_roll_rad: float = 0.0,
        waist_pitch_rad: float = 0.0,
        torso_height_delta_m: float = 0.0,
        duration_s: float = 1.2,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        state_before = self.get_robot_state()
        q_goal = dict(state_before.upper_body_q)
        q_goal[WAIST_JOINT_NAMES[0]] = float(waist_yaw_rad)
        q_goal[WAIST_JOINT_NAMES[1]] = float(waist_roll_rad)
        q_goal[WAIST_JOINT_NAMES[2]] = float(waist_pitch_rad)

        waypoints = _interpolate_waypoints(state_before.upper_body_q, q_goal, steps=6)
        dry_run = self.sim_dry_run(waypoints)
        if not dry_run.passed:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="adjust_torso",
                    status=ExecutionStatus.BLOCKED,
                    error_code=dry_run.error_code,
                    message=f"Torso adjustment blocked by dry-run gate: {dry_run.message}",
                    duration_s=time.time() - t0,
                    arguments={
                        "waist_yaw_rad": waist_yaw_rad,
                        "waist_roll_rad": waist_roll_rad,
                        "waist_pitch_rad": waist_pitch_rad,
                        "torso_height_delta_m": torso_height_delta_m,
                    },
                    proprioception=state_before,
                    dry_run=dry_run,
                )
            )
        try:
            height_applied = self.dds_bridge.set_torso_height_delta_s0(torso_height_delta_m)
        except ValueError as exc:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="adjust_torso",
                    status=ExecutionStatus.BLOCKED,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=str(exc),
                    duration_s=time.time() - t0,
                    proprioception=state_before,
                    dry_run=dry_run,
                )
            )
        exec_metrics = self.dds_bridge.send_upper_body_target(
            q_goal, duration_s=duration_s, target_weight=1.0
        )
        state_after = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="adjust_torso",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"Adjusted torso posture (height_delta={height_applied:.3f} m).",
                duration_s=time.time() - t0,
                arguments={
                    "waist_yaw_rad": waist_yaw_rad,
                    "waist_roll_rad": waist_roll_rad,
                    "waist_pitch_rad": waist_pitch_rad,
                    "torso_height_delta_m": height_applied,
                },
                proprioception=state_after,
                dry_run=dry_run,
                metrics={"max_tracking_error_rad": round(exec_metrics["max_abs_error_rad"], 6)},
            )
        )

    # ------------------------------------------------------------------
    # Group 3: Spatial & contact manipulation (4)
    # ------------------------------------------------------------------
    def move_eef(
        self,
        arm: ArmName,
        target_pose: Pose6D,
        frame: str = "pelvis",
        duration_s: float = 1.5,
        payload_kg: float = 0.0,
        avoid_obstacles: bool = True,
        match_orientation: bool = False,
        object_poses: Optional[Mapping[str, Pose6D]] = None,
        images: Optional[Mapping[str, str]] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()

        target_pelvis, err_msg = self._resolve_target_pose(target_pose, frame, object_poses)
        if target_pelvis is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_eef",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=err_msg or "Invalid target frame.",
                    duration_s=time.time() - t0,
                    arguments={"arm": arm, "frame": frame},
                    images=dict(images or {}),
                )
            )

        state_before = self.get_robot_state()
        if isinstance(self.ik_solver, FastAnalytic7DOFIKSolver):
            q_arm = self.ik_solver.solve(
                arm, target_pelvis, state_before.upper_body_q, match_orientation=match_orientation
            )
        else:
            q_arm = self.ik_solver.solve(arm, target_pelvis, state_before.upper_body_q)
        if q_arm is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_eef",
                    status=ExecutionStatus.BLOCKED,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message=(
                        f"IK failed for {arm} arm target "
                        f"({target_pelvis.x:.3f}, {target_pelvis.y:.3f}, {target_pelvis.z:.3f}) "
                        "in pelvis frame (likely outside 0.45 m reach)."
                    ),
                    duration_s=time.time() - t0,
                    arguments={
                        "arm": arm,
                        "frame": frame,
                        "target_pose": target_pose.model_dump(mode="json"),
                        "payload_kg": payload_kg,
                    },
                    proprioception=state_before,
                    images=dict(images or {}),
                )
            )

        q_goal = dict(state_before.upper_body_q)
        q_goal.update(q_arm)

        planner_used = "direct_linear"
        if avoid_obstacles and not self.planning_scene.is_empty():
            plan = self.motion_planner.plan_arm_path(
                arm=arm,
                start_q_full=state_before.upper_body_q,
                goal_q_arm=q_arm,
                scene=self.planning_scene,
            )
            if not plan.success:
                return self._record(
                    PrimitiveTrace(
                        step_index=step_idx,
                        primitive_name="move_eef",
                        status=ExecutionStatus.BLOCKED,
                        error_code=ErrorCode.SCENE_COLLISION,
                        message=f"Collision avoidance failed: {plan.message}",
                        duration_s=time.time() - t0,
                        arguments={"arm": arm, "frame": frame, "payload_kg": payload_kg},
                        proprioception=state_before,
                        images=dict(images or {}),
                    )
                )
            waypoints = plan.waypoints
            planner_used = plan.planner_used
        else:
            waypoints = _interpolate_waypoints(state_before.upper_body_q, q_goal, steps=8)

        dry_run = self.sim_dry_run(
            waypoints=waypoints, payload_kg=payload_kg, payload_arm=arm
        )
        if not dry_run.passed:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_eef",
                    status=ExecutionStatus.BLOCKED,
                    error_code=dry_run.error_code,
                    message=f"Blocked by dry-run gate: {dry_run.message}",
                    duration_s=time.time() - t0,
                    arguments={
                        "arm": arm,
                        "frame": frame,
                        "target_pose": target_pose.model_dump(mode="json"),
                        "payload_kg": payload_kg,
                    },
                    proprioception=state_before,
                    dry_run=dry_run,
                    images=dict(images or {}),
                )
            )

        if len(waypoints) > 1 and planner_used not in ("direct_linear", "direct_verified"):
            dt_wp = max(0.02, duration_s / max(1, len(waypoints)))
            exec_metrics = self.dds_bridge.follow_upper_body_trajectory(
                waypoints, dt_s=dt_wp, target_weight=1.0
            )
        else:
            exec_metrics = self.dds_bridge.send_upper_body_target(
                q_goal, duration_s=duration_s, target_weight=1.0
            )
        state_after = self.get_robot_state()
        achieved = (
            state_after.left_eef_pose_pelvis
            if arm == "left"
            else state_after.right_eef_pose_pelvis
        )
        pos_err_m = (
            float(np.linalg.norm(achieved.position_array() - target_pelvis.position_array()))
            if achieved is not None
            else -1.0
        )
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="move_eef",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"Executed {arm} arm move_eef via {planner_used} (pos_err={pos_err_m:.4f} m).",
                duration_s=time.time() - t0,
                arguments={
                    "arm": arm,
                    "frame": frame,
                    "planner": planner_used,
                    "target_pose": target_pose.model_dump(mode="json"),
                    "payload_kg": payload_kg,
                },
                proprioception=state_after,
                dry_run=dry_run,
                metrics={
                    "pos_error_m": round(pos_err_m, 5),
                    "max_tracking_error_rad": round(exec_metrics["max_abs_error_rad"], 6),
                    "rms_tracking_error_rad": round(exec_metrics["rms_error_rad"], 6),
                },
                images=dict(images or {}),
            )
        )

    def move_along_axis(
        self,
        arm: ArmName,
        axis: object,
        distance_m: float,
        frame: str = "pelvis",
        step_size_m: float = 0.008,
        speed_mps: float = 0.08,
        stop_on_force_n: float = 15.0,
        payload_kg: float = 0.0,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        del frame
        state_before = self.get_robot_state()
        start_pose = (
            state_before.left_eef_pose_pelvis
            if arm == "left"
            else state_before.right_eef_pose_pelvis
        )
        if start_pose is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_along_axis",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.BACKEND_UNAVAILABLE,
                    message="Unable to read current EEF pose.",
                    duration_s=time.time() - t0,
                )
            )
        try:
            cart_poses = generate_linear_cartesian_poses(
                start_pose, axis_vec=axis, distance_m=distance_m, step_size_m=step_size_m
            )
        except ValueError as exc:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_along_axis",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=str(exc),
                    duration_s=time.time() - t0,
                )
            )

        waypoints: List[Dict[str, float]] = []
        q_prev = dict(state_before.upper_body_q)
        for pose in cart_poses:
            q_arm = self.ik_solver.solve(arm, pose, q_prev)
            if q_arm is None:
                return self._record(
                    PrimitiveTrace(
                        step_index=step_idx,
                        primitive_name="move_along_axis",
                        status=ExecutionStatus.BLOCKED,
                        error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                        message="Cartesian linear path left reachable G1 arm workspace.",
                        duration_s=time.time() - t0,
                        arguments={"arm": arm, "axis": str(axis), "distance_m": distance_m},
                        proprioception=state_before,
                    )
                )
            q_next = dict(q_prev)
            q_next.update(q_arm)
            waypoints.append(q_next)
            q_prev = q_next

        dry_run = self.sim_dry_run(waypoints, payload_kg=payload_kg, payload_arm=arm)
        if not dry_run.passed:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_along_axis",
                    status=ExecutionStatus.BLOCKED,
                    error_code=dry_run.error_code,
                    message=f"Linear path blocked by dry-run gate: {dry_run.message}",
                    duration_s=time.time() - t0,
                    proprioception=state_before,
                    dry_run=dry_run,
                )
            )

        # Ensure arm_sdk blending weight is engaged smoothly before guarded stepping
        if self.dds_bridge.arm_sdk_weight < 0.99:
            self.dds_bridge.send_upper_body_target(
                state_before.upper_body_q, duration_s=0.6, target_weight=1.0
            )

        dt_step = max(0.02, abs(step_size_m) / max(0.02, float(speed_mps)))
        force_guard_triggered = False
        contact_force_n = 0.0
        steps_done = 0

        for wp in waypoints:
            self.dds_bridge.step_upper_body_waypoint(
                wp, dt_s=min(dt_step, 0.04), target_weight=1.0, substeps=20
            )
            steps_done += 1
            contact_force_n = self.dds_bridge.get_eef_force_n(arm)
            if contact_force_n >= float(stop_on_force_n):
                force_guard_triggered = True
                break

        state_after = self.get_robot_state()
        end_pose = (
            state_after.left_eef_pose_pelvis
            if arm == "left"
            else state_after.right_eef_pose_pelvis
        )
        traveled_m = (
            float(np.linalg.norm(end_pose.position_array() - start_pose.position_array()))
            if end_pose is not None
            else 0.0
        )
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="move_along_axis",
                status=ExecutionStatus.SUCCESS,
                error_code=(
                    ErrorCode.FORCE_GUARD_TRIGGERED if force_guard_triggered else ErrorCode.NONE
                ),
                message=(
                    f"Force guard stopped {arm} arm at {contact_force_n:.2f} N "
                    f"(traveled={traveled_m:.4f} m)."
                    if force_guard_triggered
                    else f"Completed linear move along {axis} (traveled={traveled_m:.4f} m)."
                ),
                duration_s=time.time() - t0,
                arguments={
                    "arm": arm,
                    "axis": str(axis),
                    "distance_m": distance_m,
                    "stop_on_force_n": stop_on_force_n,
                },
                proprioception=state_after,
                dry_run=dry_run,
                metrics={
                    "traveled_distance_m": round(traveled_m, 5),
                    "contact_force_n": round(contact_force_n, 3),
                    "force_guard_triggered": 1.0 if force_guard_triggered else 0.0,
                    "steps_executed": float(steps_done),
                },
            )
        )

    def follow_arc_motion(
        self,
        arm: ArmName,
        pivot_point_pelvis: Sequence[float],
        axis_direction: object,
        angle_rad: float,
        compliance_stiffness: float = 0.5,
        stop_on_force_n: float = 25.0,
        duration_s: float = 2.0,
        num_steps: int = 16,
        payload_kg: float = 0.0,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        state_before = self.get_robot_state()
        start_pose = (
            state_before.left_eef_pose_pelvis
            if arm == "left"
            else state_before.right_eef_pose_pelvis
        )
        if start_pose is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="follow_arc_motion",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.BACKEND_UNAVAILABLE,
                    message="Unable to read current EEF pose.",
                    duration_s=time.time() - t0,
                )
            )
        try:
            arc_poses = generate_arc_cartesian_poses(
                start_pose,
                pivot_pelvis=pivot_point_pelvis,
                axis_vec=axis_direction,
                angle_rad=angle_rad,
                num_steps=num_steps,
            )
        except ValueError as exc:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="follow_arc_motion",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=str(exc),
                    duration_s=time.time() - t0,
                )
            )

        waypoints: List[Dict[str, float]] = []
        q_prev = dict(state_before.upper_body_q)
        for pose in arc_poses:
            q_arm = self.ik_solver.solve(arm, pose, q_prev)
            if q_arm is None:
                return self._record(
                    PrimitiveTrace(
                        step_index=step_idx,
                        primitive_name="follow_arc_motion",
                        status=ExecutionStatus.BLOCKED,
                        error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                        message="Arc trajectory exceeded reachable G1 arm workspace.",
                        duration_s=time.time() - t0,
                        proprioception=state_before,
                    )
                )
            q_next = dict(q_prev)
            q_next.update(q_arm)
            waypoints.append(q_next)
            q_prev = q_next

        dry_run = self.sim_dry_run(waypoints, payload_kg=payload_kg, payload_arm=arm)
        if not dry_run.passed:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="follow_arc_motion",
                    status=ExecutionStatus.BLOCKED,
                    error_code=dry_run.error_code,
                    message=f"Arc trajectory blocked by dry-run gate: {dry_run.message}",
                    duration_s=time.time() - t0,
                    proprioception=state_before,
                    dry_run=dry_run,
                )
            )

        if self.dds_bridge.arm_sdk_weight < 0.99:
            self.dds_bridge.send_upper_body_target(
                state_before.upper_body_q, duration_s=0.6, target_weight=1.0
            )
        kp_scale = max(0.15, min(1.0, float(compliance_stiffness)))
        dt_step = max(0.02, min(0.05, float(duration_s) / max(1, len(waypoints))))
        force_guard_triggered = False
        contact_force_n = 0.0
        steps_done = 0

        for wp in waypoints:
            self.dds_bridge.step_upper_body_waypoint(
                wp, dt_s=dt_step, kp_scale=kp_scale, kd_scale=1.0, target_weight=1.0, substeps=15
            )
            steps_done += 1
            contact_force_n = self.dds_bridge.get_eef_force_n(arm)
            if contact_force_n >= float(stop_on_force_n):
                force_guard_triggered = True
                break

        state_after = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="follow_arc_motion",
                status=ExecutionStatus.SUCCESS,
                error_code=(
                    ErrorCode.FORCE_GUARD_TRIGGERED if force_guard_triggered else ErrorCode.NONE
                ),
                message=f"Executed compliant arc motion ({steps_done}/{len(waypoints)} steps).",
                duration_s=time.time() - t0,
                arguments={
                    "arm": arm,
                    "pivot_point_pelvis": list(pivot_point_pelvis),
                    "angle_rad": angle_rad,
                    "compliance_stiffness": kp_scale,
                },
                proprioception=state_after,
                dry_run=dry_run,
                metrics={
                    "steps_executed": float(steps_done),
                    "contact_force_n": round(contact_force_n, 3),
                    "force_guard_triggered": 1.0 if force_guard_triggered else 0.0,
                },
            )
        )

    def move_bimanual_sync(
        self,
        left_target_pose: Pose6D,
        right_target_pose: Pose6D,
        frame: str = "pelvis",
        avoid_obstacles: bool = True,
        duration_s: float = 2.0,
        payload_kg: float = 0.0,
        object_poses: Optional[Mapping[str, Pose6D]] = None,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        l_pelvis, err_l = self._resolve_target_pose(left_target_pose, frame, object_poses)
        r_pelvis, err_r = self._resolve_target_pose(right_target_pose, frame, object_poses)
        if l_pelvis is None or r_pelvis is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_bimanual_sync",
                    status=ExecutionStatus.FAILED,
                    error_code=ErrorCode.INVALID_ARGUMENT,
                    message=err_l or err_r or "Invalid target frame.",
                    duration_s=time.time() - t0,
                )
            )

        state_before = self.get_robot_state()
        q_left = self.ik_solver.solve("left", l_pelvis, state_before.upper_body_q)
        q_right = self.ik_solver.solve("right", r_pelvis, state_before.upper_body_q)
        if q_left is None or q_right is None:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_bimanual_sync",
                    status=ExecutionStatus.BLOCKED,
                    error_code=ErrorCode.WORKSPACE_OR_COM_LIMIT,
                    message="One or both arms failed IK for bimanual target.",
                    duration_s=time.time() - t0,
                    proprioception=state_before,
                )
            )

        if avoid_obstacles and not self.planning_scene.is_empty():
            plan_l = self.motion_planner.plan_arm_path(
                "left", state_before.upper_body_q, q_left, self.planning_scene
            )
            plan_r = self.motion_planner.plan_arm_path(
                "right", state_before.upper_body_q, q_right, self.planning_scene
            )
            if not plan_l.success or not plan_r.success:
                return self._record(
                    PrimitiveTrace(
                        step_index=step_idx,
                        primitive_name="move_bimanual_sync",
                        status=ExecutionStatus.BLOCKED,
                        error_code=ErrorCode.SCENE_COLLISION,
                        message=(
                            f"Bimanual obstacle planning failed: left={plan_l.message}, "
                            f"right={plan_r.message}"
                        ),
                        duration_s=time.time() - t0,
                        proprioception=state_before,
                    )
                )
            left_wps = plan_l.waypoints
            right_wps = plan_r.waypoints
        else:
            q_goal_l = dict(state_before.upper_body_q)
            q_goal_l.update(q_left)
            q_goal_r = dict(state_before.upper_body_q)
            q_goal_r.update(q_right)
            left_wps = _interpolate_waypoints(state_before.upper_body_q, q_goal_l, steps=12)
            right_wps = _interpolate_waypoints(state_before.upper_body_q, q_goal_r, steps=12)

        merged_wps = synchronize_bimanual_waypoints(
            left_wps, right_wps, base_q=state_before.upper_body_q
        )
        dry_run = self.sim_dry_run(merged_wps, payload_kg=payload_kg)
        if not dry_run.passed:
            return self._record(
                PrimitiveTrace(
                    step_index=step_idx,
                    primitive_name="move_bimanual_sync",
                    status=ExecutionStatus.BLOCKED,
                    error_code=dry_run.error_code,
                    message=f"Bimanual trajectory blocked by dry-run gate: {dry_run.message}",
                    duration_s=time.time() - t0,
                    proprioception=state_before,
                    dry_run=dry_run,
                )
            )

        dt_wp = max(0.02, float(duration_s) / max(1, len(merged_wps)))
        if self.dds_bridge.arm_sdk_weight < 0.99:
            self.dds_bridge.send_upper_body_target(
                state_before.upper_body_q, duration_s=0.6, target_weight=1.0
            )
        exec_metrics = self.dds_bridge.follow_upper_body_trajectory(
            merged_wps, dt_s=dt_wp, target_weight=1.0
        )
        state_after = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="move_bimanual_sync",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=f"Executed synchronized bimanual motion ({len(merged_wps)} waypoints).",
                duration_s=time.time() - t0,
                arguments={"frame": frame, "payload_kg": payload_kg},
                proprioception=state_after,
                dry_run=dry_run,
                metrics={
                    "waypoints": float(len(merged_wps)),
                    "max_tracking_error_rad": round(exec_metrics["max_abs_error_rad"], 6),
                },
            )
        )

    # ------------------------------------------------------------------
    # Group 4: End effector (2)
    # ------------------------------------------------------------------
    def set_hand(
        self,
        arm: ArmName,
        preset: HandPreset = "open",
        width_m: Optional[float] = None,
        torque_limit_nm: float = 3.0,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        fb = self.dds_bridge.set_hand(
            arm=arm, preset=preset, width_m=width_m, torque_limit_nm=torque_limit_nm
        )
        state = self.get_robot_state()
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="set_hand",
                status=ExecutionStatus.SUCCESS,
                error_code=ErrorCode.NONE,
                message=(
                    f"Set {arm} hand to {fb.preset!r} (aperture={fb.aperture_m:.3f} m, "
                    f"contact={fb.is_in_contact}, slip={fb.slip_detected})."
                ),
                duration_s=time.time() - t0,
                arguments={"arm": arm, "feedback": fb.model_dump(mode="json")},
                proprioception=state,
                metrics={
                    "aperture_m": fb.aperture_m,
                    "applied_force_n": fb.applied_force_n,
                    "is_in_contact": 1.0 if fb.is_in_contact else 0.0,
                    "slip_detected": 1.0 if fb.slip_detected else 0.0,
                },
            )
        )

    def release_and_retract(
        self,
        arm: ArmName,
        retract_distance_m: float = 0.08,
        retract_axis: object = "-x",
        duration_s: float = 1.0,
    ) -> PrimitiveTrace:
        t0 = time.time()
        step_idx = self._next_step_index()
        hand_trace = self.set_hand(arm=arm, preset="open")
        retract_trace = self.move_along_axis(
            arm=arm,
            axis=retract_axis,
            distance_m=retract_distance_m,
            speed_mps=max(0.05, retract_distance_m / max(0.2, duration_s)),
            stop_on_force_n=20.0,
        )
        return self._record(
            PrimitiveTrace(
                step_index=step_idx,
                primitive_name="release_and_retract",
                status=retract_trace.status,
                error_code=retract_trace.error_code,
                message=(
                    f"Released {arm} hand and retracted along {retract_axis} "
                    f"({retract_trace.metrics.get('traveled_distance_m', 0.0):.4f} m)."
                ),
                duration_s=time.time() - t0,
                arguments={
                    "arm": arm,
                    "retract_distance_m": retract_distance_m,
                    "retract_axis": str(retract_axis),
                    "hand_status": hand_trace.status.value,
                },
                proprioception=retract_trace.proprioception,
                dry_run=retract_trace.dry_run,
                metrics=dict(retract_trace.metrics),
            )
        )

    def get_llm_context_history(self) -> List[Dict[str, Any]]:
        """Export LLM-ready trace history enforcing >3-step HD image pruning."""
        return self.history.to_llm_context()
