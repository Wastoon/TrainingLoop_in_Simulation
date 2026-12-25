"""Core Pydantic v2 data schemas for the G1 Agentic Harness."""

from __future__ import annotations

from enum import Enum
import math
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from roboticx_sim_harness.core.g1_specs import G1SafetyLimits


class ExecutionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    PARTIAL = "PARTIAL"
    ABORTED = "ABORTED"


class ErrorCode(str, Enum):
    NONE = "NONE"
    WORKSPACE_OR_COM_LIMIT = "WORKSPACE_OR_COM_LIMIT"
    SELF_COLLISION = "SELF_COLLISION"
    SCENE_COLLISION = "SCENE_COLLISION"
    TORQUE_LIMIT_EXCEEDED = "TORQUE_LIMIT_EXCEEDED"
    VISUAL_OCCLUSION_AND_TILT_RISK = "VISUAL_OCCLUSION_AND_TILT_RISK"
    LOWER_BODY_ISOLATION_VIOLATION = "LOWER_BODY_ISOLATION_VIOLATION"
    IK_NO_SOLUTION = "IK_NO_SOLUTION"
    FORCE_GUARD_TRIGGERED = "FORCE_GUARD_TRIGGERED"
    DDS_TIMEOUT = "DDS_TIMEOUT"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"


HandPreset = Literal["open", "close", "pinch", "power_grasp", "point", "hook"]


class HandFeedback(BaseModel):
    """End-effector hand configuration, force limit, and tactile feedback."""

    arm: Literal["left", "right"]
    preset: HandPreset = "open"
    aperture_m: float = 0.08
    applied_force_n: float = 0.0
    torque_limit_nm: float = 3.0
    is_in_contact: bool = False
    slip_detected: bool = False


def _euler_xyz_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _matrix_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


class Pose6D(BaseModel):
    """6-DOF rigid pose in meters and radians (ZYX yaw-pitch-roll convention)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def position_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def to_matrix(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _euler_xyz_to_matrix(self.roll, self.pitch, self.yaw)
        T[:3, 3] = self.position_array()
        return T

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> "Pose6D":
        if T.shape != (4, 4):
            raise ValueError(f"Expected 4x4 transform matrix, got {T.shape}.")
        roll, pitch, yaw = _matrix_to_euler_xyz(T[:3, :3])
        return cls(
            x=float(T[0, 3]),
            y=float(T[1, 3]),
            z=float(T[2, 3]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
        )


class CameraExtrinsics(BaseModel):
    """Camera mounting extrinsics (OpenGL camera frame: -Z forward, +X right, +Y up)."""

    name: str
    parent_link: str
    position_xyz: Tuple[float, float, float]
    quaternion_wxyz_opengl: Tuple[float, float, float, float]
    fov_y_deg: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


class ProprioceptionSummary(BaseModel):
    """Snapshot of robot state keyed strictly by canonical joint names."""

    timestamp_s: float = Field(default_factory=time.time)
    upper_body_q: Dict[str, float] = Field(default_factory=dict)
    upper_body_dq: Dict[str, float] = Field(default_factory=dict)
    upper_body_tau: Dict[str, float] = Field(default_factory=dict)
    arm_sdk_weight: float = 0.0
    s0_wbc_active: bool = True
    pelvis_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    com_offset_xy_m: Tuple[float, float] = (0.0, 0.0)
    left_eef_pose_pelvis: Optional[Pose6D] = None
    right_eef_pose_pelvis: Optional[Pose6D] = None
    base_pose_2d: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    torso_height_delta_m: float = 0.0
    hand_states: Dict[str, HandFeedback] = Field(default_factory=dict)


class PerceptionDiagnostics(BaseModel):
    """Visibility, occlusion, and pose uncertainty diagnostics from Layer 2 perception."""

    target_object_id: Optional[str] = None
    visibility_score: float = 1.0
    occlusion_ratio: float = 0.0
    pose_uncertainty_m: float = 0.0
    tilt_risk_score: float = 0.0
    recommended_inspect_arm: Optional[str] = None
    notes: str = ""


class ObjectDetection3D(BaseModel):
    """3D localized object output from ``locate_object_3d`` / ``scan_environment``."""

    object_id: str
    label: str
    pose_pelvis: Pose6D
    bbox_size_m: Tuple[float, float, float] = (0.08, 0.08, 0.08)
    confidence: float = 1.0
    diagnostics: PerceptionDiagnostics = Field(default_factory=PerceptionDiagnostics)


class AffordanceCandidate(BaseModel):
    """A 6D grasp or interaction affordance candidate."""

    candidate_id: str
    affordance_type: str = "grasp"
    grasp_pose_pelvis: Pose6D
    approach_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    keypoint_pelvis: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    score: float = 1.0
    recommended_arm: Literal["left", "right"] = "right"


class AffordanceResult(BaseModel):
    """Affordance detection output with optional articulated hinge parameters."""

    object_id: str
    task_hint: str = "grasp"
    candidates: List[AffordanceCandidate] = Field(default_factory=list)
    hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None
    hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None


class DryRunDiagnostics(BaseModel):
    """Result of mandatory MuJoCo online physical pre-execution check."""

    passed: bool
    error_code: ErrorCode = ErrorCode.NONE
    message: str = "OK"
    backend_used: str = "analytic_fallback"
    self_collision_detected: bool = False
    scene_collision_detected: bool = False
    min_clearance_m: float = 1.0
    max_torque_ratio: float = 0.0
    max_torque_joint: Optional[str] = None
    max_com_offset_m: float = 0.0
    max_arm_reach_m: float = 0.0
    violated_joints: List[str] = Field(default_factory=list)


class PrimitiveTrace(BaseModel):
    """Structured execution record for a single Harness atomic primitive call."""

    step_index: int
    primitive_name: str
    status: ExecutionStatus
    error_code: ErrorCode = ErrorCode.NONE
    message: str = ""
    timestamp_s: float = Field(default_factory=time.time)
    duration_s: float = 0.0
    arguments: Dict[str, Any] = Field(default_factory=dict)
    proprioception: Optional[ProprioceptionSummary] = None
    perception: Optional[PerceptionDiagnostics] = None
    dry_run: Optional[DryRunDiagnostics] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    # Mapping camera_name -> encoded image or file path/placeholder (pruned past window)
    images: Dict[str, str] = Field(default_factory=dict)

    def to_llm_context(self, keep_images: bool = True) -> Dict[str, Any]:
        """Serialize trace for S2 context, dropping HD images when outside window."""
        payload: Dict[str, Any] = {
            "step_index": self.step_index,
            "primitive_name": self.primitive_name,
            "status": self.status.value,
            "error_code": self.error_code.value,
            "message": self.message,
            "duration_s": round(self.duration_s, 4),
            "arguments": self.arguments,
            "metrics": self.metrics,
        }
        if self.dry_run is not None:
            payload["dry_run"] = self.dry_run.model_dump(mode="json")
        if self.perception is not None:
            payload["perception"] = self.perception.model_dump(mode="json")
        if self.proprioception is not None:
            payload["proprioception_summary"] = {
                "arm_sdk_weight": round(self.proprioception.arm_sdk_weight, 3),
                "s0_wbc_active": self.proprioception.s0_wbc_active,
                "com_offset_xy_m": [
                    round(v, 4) for v in self.proprioception.com_offset_xy_m
                ],
                "left_eef_pose_pelvis": (
                    self.proprioception.left_eef_pose_pelvis.model_dump(mode="json")
                    if self.proprioception.left_eef_pose_pelvis
                    else None
                ),
                "right_eef_pose_pelvis": (
                    self.proprioception.right_eef_pose_pelvis.model_dump(mode="json")
                    if self.proprioception.right_eef_pose_pelvis
                    else None
                ),
            }
        if keep_images and self.images:
            payload["images"] = dict(self.images)
            payload["images_pruned"] = False
        else:
            payload["images"] = {}
            payload["images_pruned"] = bool(self.images)
        return payload


class TraceHistoryWindow:
    """Sliding-window manager enforcing <= max_image_steps retained HD images."""

    def __init__(
        self, max_image_steps: int = G1SafetyLimits.MAX_HISTORY_IMAGE_STEPS
    ) -> None:
        if max_image_steps < 0:
            raise ValueError("max_image_steps must be >= 0.")
        self.max_image_steps = max_image_steps
        self._traces: List[PrimitiveTrace] = []

    def append(self, trace: PrimitiveTrace) -> None:
        self._traces.append(trace)

    @property
    def traces(self) -> List[PrimitiveTrace]:
        return list(self._traces)

    def __len__(self) -> int:
        return len(self._traces)

    def to_llm_context(self) -> List[Dict[str, Any]]:
        total = len(self._traces)
        cutoff = max(0, total - self.max_image_steps)
        return [
            trace.to_llm_context(keep_images=(idx >= cutoff))
            for idx, trace in enumerate(self._traces)
        ]
