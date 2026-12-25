"""Layer 3 MCP Protocol Gateway exposing all 16 G1 tools & 2 resources via JSON-RPC 2.0."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.g1_specs import (
    ARM_SDK_WEIGHT_INDEX,
    G1SafetyLimits,
    LEFT_ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    WAIST_JOINT_NAMES,
)
from roboticx_sim_harness.core.harness import ATOMIC_PRIMITIVE_NAMES, G1HarnessAPI
from roboticx_sim_harness.core.schemas import Pose6D, PrimitiveTrace
from roboticx_sim_harness.core.skill_library import SkillLibrary


@dataclass(frozen=True)
class MCPToolDefinition:
    name: str
    description: str
    input_schema: Dict[str, Any]

    def to_mcp_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


@dataclass(frozen=True)
class MCPResourceDefinition:
    uri: str
    name: str
    description: str
    mime_type: str = "application/json"

    def to_mcp_dict(self) -> Dict[str, Any]:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }


_POSE6D_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "x": {"type": "number"},
        "y": {"type": "number"},
        "z": {"type": "number"},
        "roll": {"type": "number", "default": 0.0},
        "pitch": {"type": "number", "default": 0.0},
        "yaw": {"type": "number", "default": 0.0},
    },
    "required": ["x", "y", "z"],
}


def _coerce_vec3(raw: Any, field_name: str = "vector") -> List[float]:
    """Accept either [x, y, z] list/tuple or {'x': ..., 'y': ..., 'z': ...} dict."""
    if isinstance(raw, dict):
        lowered = {str(k).lower(): v for k, v in raw.items()}
        if all(axis in lowered for axis in ("x", "y", "z")):
            return [float(lowered["x"]), float(lowered["y"]), float(lowered["z"])]
        raise ValueError(
            f"{field_name} dict must contain keys 'x', 'y', 'z'; got {sorted(raw.keys())}."
        )
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    raise ValueError(
        f"{field_name} must be [x, y, z] list or {{'x','y','z'}} dict; got {raw!r}."
    )


def _coerce_pose6d(raw: Any) -> Pose6D:
    """Accept Pose6D, dict {'x','y','z',...}, or list [x,y,z] / [x,y,z,roll,pitch,yaw]."""
    if isinstance(raw, Pose6D):
        return raw
    if isinstance(raw, dict):
        lowered = {str(k).lower(): v for k, v in raw.items()}
        return Pose6D(**lowered)
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        vals = [float(v) for v in raw]
        return Pose6D(
            x=vals[0],
            y=vals[1],
            z=vals[2],
            roll=vals[3] if len(vals) > 3 else 0.0,
            pitch=vals[4] if len(vals) > 4 else 0.0,
            yaw=vals[5] if len(vals) > 5 else 0.0,
        )
    raise ValueError(f"target_pose must be Pose6D dict or [x,y,z,...] list; got {raw!r}.")


def _build_tool_definitions() -> List[MCPToolDefinition]:
    return [
        # Perception & active vision (4)
        MCPToolDefinition(
            name="scan_environment",
            description="Scan the open environment using head/wrist RGB-D cameras.",
            input_schema={
                "type": "object",
                "properties": {
                    "camera_ids": {"type": "array", "items": {"type": "string"}},
                    "include_pointcloud": {"type": "boolean", "default": False},
                },
            },
        ),
        MCPToolDefinition(
            name="locate_object_3d",
            description="Open-vocabulary 3D object localization with occlusion & uncertainty diagnostics.",
            input_schema={
                "type": "object",
                "properties": {
                    "object_query": {"type": "string"},
                    "prefer_cameras": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["object_query"],
            },
        ),
        MCPToolDefinition(
            name="detect_affordance",
            description="Predict 6D grasp/interaction affordance candidates and articulated hinge axes.",
            input_schema={
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "task_hint": {"type": "string", "default": "grasp"},
                },
                "required": ["object_id"],
            },
        ),
        MCPToolDefinition(
            name="move_arm_to_inspect",
            description="Move idle arm's wrist camera to a spherical viewpoint facing an occluded target.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_point_pelvis": {"type": "array", "items": {"type": "number"}},
                    "distance_m": {"type": "number", "default": 0.28},
                    "elevation_deg": {"type": "number", "default": 25.0},
                    "azimuth_deg": {"type": "number", "default": 0.0},
                    "duration_s": {"type": "number", "default": 1.5},
                    "avoid_obstacles": {"type": "boolean", "default": True},
                },
                "required": ["arm", "target_point_pelvis"],
            },
        ),
        # Locomotion & stance (3)
        MCPToolDefinition(
            name="navigate_to_object",
            description="Delegate high-level approach walk to resident S0 WBC to stand near target object.",
            input_schema={
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "stand_distance_m": {"type": "number", "default": 0.35},
                    "approach_yaw_rad": {"type": "number"},
                },
                "required": ["object_id"],
            },
        ),
        MCPToolDefinition(
            name="walk_relative",
            description="Send relative XY/yaw displacement to resident S0 WBC (legs 0-11 remain isolated).",
            input_schema={
                "type": "object",
                "properties": {
                    "dx_m": {"type": "number"},
                    "dy_m": {"type": "number"},
                    "dyaw_rad": {"type": "number", "default": 0.0},
                    "max_linear_speed_mps": {"type": "number", "default": 0.4},
                    "max_yaw_speed_rps": {"type": "number", "default": 0.5},
                },
                "required": ["dx_m", "dy_m"],
            },
        ),
        MCPToolDefinition(
            name="adjust_torso",
            description="Adjust waist posture and S0 WBC crouch offset to expand upper-body workspace.",
            input_schema={
                "type": "object",
                "properties": {
                    "waist_yaw_rad": {"type": "number", "default": 0.0},
                    "waist_roll_rad": {"type": "number", "default": 0.0},
                    "waist_pitch_rad": {"type": "number", "default": 0.0},
                    "torso_height_delta_m": {"type": "number", "default": 0.0},
                    "duration_s": {"type": "number", "default": 1.2},
                },
            },
        ),
        # Spatial & contact manipulation (4)
        MCPToolDefinition(
            name="move_eef",
            description="Move end effector in pelvis or object:<id> frame with obstacle avoidance & dry-run gate.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pose": _POSE6D_SCHEMA,
                    "frame": {"type": "string", "default": "pelvis"},
                    "duration_s": {"type": "number", "default": 1.5},
                    "payload_kg": {"type": "number", "default": 0.0},
                    "avoid_obstacles": {"type": "boolean", "default": True},
                    "match_orientation": {"type": "boolean", "default": False},
                },
                "required": ["arm", "target_pose"],
            },
        ),
        MCPToolDefinition(
            name="move_along_axis",
            description="Force-guarded straight-line Cartesian motion for pressing, pulling drawers, or gentle placement.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "axis": {"type": "string"},
                    "distance_m": {"type": "number"},
                    "frame": {"type": "string", "default": "pelvis"},
                    "step_size_m": {"type": "number", "default": 0.008},
                    "speed_mps": {"type": "number", "default": 0.08},
                    "stop_on_force_n": {"type": "number", "default": 15.0},
                    "payload_kg": {"type": "number", "default": 0.0},
                },
                "required": ["arm", "axis", "distance_m"],
            },
        ),
        MCPToolDefinition(
            name="follow_arc_motion",
            description="Compliant SE(3) arc motion around a hinge pivot for cabinet doors and knobs.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "pivot_point_pelvis": {"type": "array", "items": {"type": "number"}},
                    "axis_direction": {"type": "string"},
                    "angle_rad": {"type": "number"},
                    "compliance_stiffness": {"type": "number", "default": 0.5},
                    "stop_on_force_n": {"type": "number", "default": 25.0},
                    "duration_s": {"type": "number", "default": 2.0},
                    "num_steps": {"type": "integer", "default": 16},
                    "payload_kg": {"type": "number", "default": 0.0},
                },
                "required": ["arm", "pivot_point_pelvis", "axis_direction", "angle_rad"],
            },
        ),
        MCPToolDefinition(
            name="move_bimanual_sync",
            description="Synchronized phase-locked dual-arm motion with joint self-collision & CoM gating.",
            input_schema={
                "type": "object",
                "properties": {
                    "left_target_pose": _POSE6D_SCHEMA,
                    "right_target_pose": _POSE6D_SCHEMA,
                    "frame": {"type": "string", "default": "pelvis"},
                    "avoid_obstacles": {"type": "boolean", "default": True},
                    "duration_s": {"type": "number", "default": 2.0},
                    "payload_kg": {"type": "number", "default": 0.0},
                },
                "required": ["left_target_pose", "right_target_pose"],
            },
        ),
        # End effector (2)
        MCPToolDefinition(
            name="set_hand",
            description="Set hand preset aperture and torque limit, returning contact/slip feedback.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "preset": {
                        "type": "string",
                        "enum": ["open", "close", "pinch", "power_grasp", "point", "hook"],
                        "default": "open",
                    },
                    "width_m": {"type": "number"},
                    "torque_limit_nm": {"type": "number", "default": 3.0},
                },
                "required": ["arm"],
            },
        ),
        MCPToolDefinition(
            name="release_and_retract",
            description="Open hand and safely retract arm along specified axis.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "retract_distance_m": {"type": "number", "default": 0.08},
                    "retract_axis": {"type": "string", "default": "-x"},
                    "duration_s": {"type": "number", "default": 1.0},
                },
                "required": ["arm"],
            },
        ),
        # Learned policy & sim gating (3)
        MCPToolDefinition(
            name="run_s1_skill",
            description="Invoke a registered high-frequency S1 policy (ACT / Diffusion Policy) with low-freq monitoring.",
            input_schema={
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string"},
                    "target_object_id": {"type": "string"},
                    "max_duration_s": {"type": "number", "default": 5.0},
                    "monitor_hz": {"type": "number", "default": 5.0},
                    "payload_kg": {"type": "number", "default": 0.0},
                },
                "required": ["skill_name"],
            },
        ),
        MCPToolDefinition(
            name="sim_dry_run",
            description="Run MuJoCo online physical pre-execution validation on upper-body joint waypoints.",
            input_schema={
                "type": "object",
                "properties": {
                    "waypoints": {"type": "array", "items": {"type": "object"}},
                    "payload_kg": {"type": "number", "default": 0.0},
                    "payload_arm": {"type": "string", "enum": ["left", "right"], "default": "right"},
                },
                "required": ["waypoints"],
            },
        ),
        MCPToolDefinition(
            name="get_robot_state",
            description="Read current G1 upper-body proprioception, base pose, hand states, and EEF poses.",
            input_schema={"type": "object", "properties": {}},
        ),
    ]


class G1MCPGateway:
    """Protocol-level MCP gateway serving both stdio and streamable-http transports."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        harness: Optional[G1HarnessAPI] = None,
        skill_library: Optional[SkillLibrary] = None,
        server_name: str = "roboticx-g1-harness",
        max_history_image_steps: int = G1SafetyLimits.MAX_HISTORY_IMAGE_STEPS,
        image_hook: Optional[Callable[[str, Dict[str, Any]], Dict[str, str]]] = None,
    ) -> None:
        self.harness = harness or G1HarnessAPI(
            max_history_image_steps=max_history_image_steps
        )
        self.skill_library = skill_library or SkillLibrary.with_default_skills()
        self.server_name = server_name
        self.max_history_image_steps = int(max_history_image_steps)
        self._image_hook = image_hook

        self._tools: Dict[str, MCPToolDefinition] = {
            t.name: t for t in _build_tool_definitions()
        }
        assert set(self._tools.keys()) == set(ATOMIC_PRIMITIVE_NAMES)

        self._resources: Dict[str, MCPResourceDefinition] = {
            "g1://embodiment/specs": MCPResourceDefinition(
                uri="g1://embodiment/specs",
                name="G1 29-DOF Embodiment Specs",
                description="Joint groups, S0 WBC isolation rules, safety limits, and camera extrinsics.",
            ),
            "g1://skills/active": MCPResourceDefinition(
                uri="g1://skills/active",
                name="Active Skill Library",
                description="Dynamic symbolic S2 skills and hot-reloaded S1 learned policies.",
            ),
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        return [self._tools[name].to_mcp_dict() for name in ATOMIC_PRIMITIVE_NAMES]

    def list_resources(self) -> List[Dict[str, Any]]:
        return [res.to_mcp_dict() for res in self._resources.values()]

    def read_resource(self, uri: str) -> Dict[str, Any]:
        if uri == "g1://embodiment/specs":
            ext_path = (
                get_repo_root() / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
            )
            cameras = (
                [c.model_dump(mode="json") for c in load_camera_extrinsics(ext_path)]
                if ext_path.exists()
                else []
            )
            return {
                "embodiment": "unitree_g1_29dof",
                "arm_sdk_weight_index": ARM_SDK_WEIGHT_INDEX,
                "s0_isolated_leg_joints": list(LEG_JOINT_NAMES),
                "upper_body_joints": {
                    "waist": list(WAIST_JOINT_NAMES),
                    "left_arm": list(LEFT_ARM_JOINT_NAMES),
                    "right_arm": list(RIGHT_ARM_JOINT_NAMES),
                },
                "safety_limits": {
                    "max_arm_reach_m": G1SafetyLimits.MAX_ARM_REACH_M,
                    "max_single_arm_payload_kg": G1SafetyLimits.MAX_SINGLE_ARM_PAYLOAD_KG,
                    "max_torque_ratio": G1SafetyLimits.MAX_TORQUE_RATIO,
                    "max_com_horizontal_offset_m": G1SafetyLimits.MAX_COM_HORIZONTAL_OFFSET_M,
                    "max_history_image_steps": self.max_history_image_steps,
                },
                "cameras": cameras,
            }
        if uri == "g1://skills/active":
            return {
                "symbolic_skills": self.skill_library.to_json_dict(),
                "learned_s1_skills": self.harness.s1_registry.list_skills(),
            }
        raise KeyError(f"Unknown MCP resource URI: {uri!r}")

    def _trace_to_result(self, trace: PrimitiveTrace) -> Dict[str, Any]:
        return trace.to_llm_context(keep_images=True)

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown MCP tool: {name!r}")
        args = dict(arguments or {})
        extra_images = (
            self._image_hook(name, args) if self._image_hook is not None else {}
        )

        if name == "scan_environment":
            return self._trace_to_result(
                self.harness.scan_environment(
                    camera_ids=args.get("camera_ids"),
                    include_pointcloud=bool(args.get("include_pointcloud", False)),
                    images=extra_images,
                )
            )
        if name == "locate_object_3d":
            return self._trace_to_result(
                self.harness.locate_object_3d(
                    object_query=str(args["object_query"]),
                    prefer_cameras=args.get("prefer_cameras"),
                    images=extra_images,
                )
            )
        if name == "detect_affordance":
            return self._trace_to_result(
                self.harness.detect_affordance(
                    object_id=str(args["object_id"]),
                    task_hint=str(args.get("task_hint", "grasp")),
                    images=extra_images,
                )
            )
        if name == "move_arm_to_inspect":
            return self._trace_to_result(
                self.harness.move_arm_to_inspect(
                    arm=args["arm"],
                    target_point_pelvis=_coerce_vec3(
                        args["target_point_pelvis"], "target_point_pelvis"
                    ),
                    distance_m=float(args.get("distance_m", 0.28)),
                    elevation_deg=float(args.get("elevation_deg", 25.0)),
                    azimuth_deg=float(args.get("azimuth_deg", 0.0)),
                    duration_s=float(args.get("duration_s", 1.5)),
                    avoid_obstacles=bool(args.get("avoid_obstacles", True)),
                    images=extra_images,
                )
            )
        if name == "navigate_to_object":
            tr = self.harness.navigate_to_object(
                object_id=str(args["object_id"]),
                stand_distance_m=float(args.get("stand_distance_m", 0.35)),
                approach_yaw_rad=args.get("approach_yaw_rad"),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "walk_relative":
            tr = self.harness.walk_relative(
                dx_m=float(args["dx_m"]),
                dy_m=float(args["dy_m"]),
                dyaw_rad=float(args.get("dyaw_rad", 0.0)),
                max_linear_speed_mps=float(args.get("max_linear_speed_mps", 0.4)),
                max_yaw_speed_rps=float(args.get("max_yaw_speed_rps", 0.5)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "adjust_torso":
            tr = self.harness.adjust_torso(
                waist_yaw_rad=float(args.get("waist_yaw_rad", 0.0)),
                waist_roll_rad=float(args.get("waist_roll_rad", 0.0)),
                waist_pitch_rad=float(args.get("waist_pitch_rad", 0.0)),
                torso_height_delta_m=float(args.get("torso_height_delta_m", 0.0)),
                duration_s=float(args.get("duration_s", 1.2)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "move_eef":
            return self._trace_to_result(
                self.harness.move_eef(
                    arm=args["arm"],
                    target_pose=_coerce_pose6d(args["target_pose"]),
                    frame=str(args.get("frame", "pelvis")),
                    duration_s=float(args.get("duration_s", 1.5)),
                    payload_kg=float(args.get("payload_kg", 0.0)),
                    avoid_obstacles=bool(args.get("avoid_obstacles", True)),
                    match_orientation=bool(args.get("match_orientation", False)),
                    images=extra_images,
                )
            )
        if name == "move_along_axis":
            raw_axis = args["axis"]
            axis_arg: Any = (
                raw_axis
                if isinstance(raw_axis, str)
                else _coerce_vec3(raw_axis, "axis")
            )
            tr = self.harness.move_along_axis(
                arm=args["arm"],
                axis=axis_arg,
                distance_m=float(args["distance_m"]),
                frame=str(args.get("frame", "pelvis")),
                step_size_m=float(args.get("step_size_m", 0.008)),
                speed_mps=float(args.get("speed_mps", 0.08)),
                stop_on_force_n=float(args.get("stop_on_force_n", 15.0)),
                payload_kg=float(args.get("payload_kg", 0.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "follow_arc_motion":
            raw_dir = args["axis_direction"]
            dir_arg: Any = (
                raw_dir
                if isinstance(raw_dir, str)
                else _coerce_vec3(raw_dir, "axis_direction")
            )
            tr = self.harness.follow_arc_motion(
                arm=args["arm"],
                pivot_point_pelvis=_coerce_vec3(
                    args["pivot_point_pelvis"], "pivot_point_pelvis"
                ),
                axis_direction=dir_arg,
                angle_rad=float(args["angle_rad"]),
                compliance_stiffness=float(args.get("compliance_stiffness", 0.5)),
                stop_on_force_n=float(args.get("stop_on_force_n", 25.0)),
                duration_s=float(args.get("duration_s", 2.0)),
                num_steps=int(args.get("num_steps", 16)),
                payload_kg=float(args.get("payload_kg", 0.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "move_bimanual_sync":
            tr = self.harness.move_bimanual_sync(
                left_target_pose=_coerce_pose6d(args["left_target_pose"]),
                right_target_pose=_coerce_pose6d(args["right_target_pose"]),
                frame=str(args.get("frame", "pelvis")),
                avoid_obstacles=bool(args.get("avoid_obstacles", True)),
                duration_s=float(args.get("duration_s", 2.0)),
                payload_kg=float(args.get("payload_kg", 0.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "set_hand":
            tr = self.harness.set_hand(
                arm=args["arm"],
                preset=args.get("preset", "open"),
                width_m=args.get("width_m"),
                torque_limit_nm=float(args.get("torque_limit_nm", 3.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "release_and_retract":
            tr = self.harness.release_and_retract(
                arm=args["arm"],
                retract_distance_m=float(args.get("retract_distance_m", 0.08)),
                retract_axis=args.get("retract_axis", "-x"),
                duration_s=float(args.get("duration_s", 1.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "run_s1_skill":
            tr = self.harness.run_s1_skill(
                skill_name=str(args["skill_name"]),
                target_object_id=args.get("target_object_id"),
                max_duration_s=float(args.get("max_duration_s", 5.0)),
                monitor_hz=float(args.get("monitor_hz", 5.0)),
                payload_kg=float(args.get("payload_kg", 0.0)),
            )
            if extra_images:
                tr.images.update(extra_images)
            return self._trace_to_result(tr)
        if name == "sim_dry_run":
            diag = self.harness.sim_dry_run(
                waypoints=list(args["waypoints"]),
                payload_kg=float(args.get("payload_kg", 0.0)),
                payload_arm=str(args.get("payload_arm", "right")),
            )
            return diag.model_dump(mode="json")
        if name == "get_robot_state":
            state = self.harness.get_robot_state().model_dump(mode="json")
            if extra_images:
                state["images"] = dict(extra_images)
            return state
        raise KeyError(f"Unhandled MCP tool: {name!r}")

    def get_sliding_window_context(self) -> List[Dict[str, Any]]:
        """Return LLM-ready history retaining HD images on only the latest <= 3 steps."""
        return self.harness.get_llm_context_history()

    def handle_jsonrpc_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a single MCP JSON-RPC 2.0 request dict."""
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": True},
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": "0.1.0",
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                payload = self.call_tool(tool_name, tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "structuredContent": payload,
                    "isError": False,
                }
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                uri = params.get("uri", "")
                data = self.read_resource(uri)
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data),
                        }
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method!r}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:  # pragma: no cover - defensive protocol error
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
            }
