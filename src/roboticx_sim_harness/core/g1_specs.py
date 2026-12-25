"""Canonical Unitree G1 (29-DOF) joint specifications, name mapping, and kinematics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Mapping, Tuple

import numpy as np

JointGroup = Literal["leg", "waist", "left_arm", "right_arm"]
ArmName = Literal["left", "right"]


class LowerBodyIsolationError(PermissionError):
    """Raised when Harness or S2 attempts to command S0-isolated leg joints."""


# Indices 0-11: strictly owned by resident S0 WBC standing/walking controller.
LEG_JOINT_NAMES: Tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Indices 12-14: waist
WAIST_JOINT_NAMES: Tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)

# Indices 15-21: left arm
LEFT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

# Indices 22-28: right arm
RIGHT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

UPPER_BODY_JOINT_NAMES: Tuple[str, ...] = (
    WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
)

ALL_G1_29DOF_JOINTS: Tuple[str, ...] = LEG_JOINT_NAMES + UPPER_BODY_JOINT_NAMES

# Unitree SDK2 rt/arm_sdk blending weight slot index
ARM_SDK_WEIGHT_INDEX: int = 29
ARM_SDK_BUFFER_SIZE: int = 35  # Standard Unitree G1 motor_cmd buffer >= 30 slots


class G1SafetyLimits:
    """Hard physical and context-window guardrails for G1 29-DOF."""

    MAX_ARM_REACH_M: float = 0.45
    MAX_SINGLE_ARM_PAYLOAD_KG: float = 2.0
    MAX_TORQUE_RATIO: float = 0.90
    MAX_COM_HORIZONTAL_OFFSET_M: float = 0.12
    MAX_HISTORY_IMAGE_STEPS: int = 3
    MAX_WEIGHT_RAMP_RATE_PER_S: float = 2.0
    MIN_SELF_COLLISION_DISTANCE_M: float = 0.04


@dataclass(frozen=True)
class JointSpec:
    name: str
    sdk_index: int
    group: JointGroup
    q_min: float
    q_max: float
    torque_limit_nm: float
    default_kp: float
    default_kd: float


def _build_default_joint_specs() -> Dict[str, JointSpec]:
    specs: Dict[str, JointSpec] = {}
    limits_by_name: Dict[str, Tuple[float, float, float, float, float]] = {
        # Leg joints (S0 WBC managed; reference limits only)
        "hip_pitch": (-2.53, 2.88, 88.0, 100.0, 5.0),
        "hip_roll": (-0.52, 2.97, 139.0, 100.0, 5.0),
        "hip_yaw": (-2.76, 2.76, 88.0, 80.0, 4.0),
        "knee": (-0.09, 2.88, 139.0, 120.0, 6.0),
        "ankle_pitch": (-0.87, 0.52, 50.0, 40.0, 2.0),
        "ankle_roll": (-0.26, 0.26, 50.0, 40.0, 2.0),
        # Waist joints
        "waist_yaw": (-2.62, 2.62, 88.0, 120.0, 6.0),
        "waist_roll": (-0.52, 0.52, 50.0, 120.0, 6.0),
        "waist_pitch": (-0.52, 0.52, 50.0, 120.0, 6.0),
        # Arm joints
        "shoulder_pitch": (-3.09, 2.67, 25.0, 60.0, 3.0),
        "shoulder_roll": (-1.59, 2.25, 25.0, 60.0, 3.0),
        "shoulder_yaw": (-2.62, 2.62, 25.0, 55.0, 2.8),
        "elbow": (-1.05, 2.09, 25.0, 50.0, 2.5),
        "wrist_roll": (-1.97, 1.97, 10.0, 30.0, 1.5),
        "wrist_pitch": (-1.61, 1.61, 10.0, 30.0, 1.5),
        "wrist_yaw": (-1.61, 1.61, 10.0, 30.0, 1.5),
    }

    for idx, name in enumerate(ALL_G1_29DOF_JOINTS):
        if name in LEG_JOINT_NAMES:
            group: JointGroup = "leg"
        elif name in WAIST_JOINT_NAMES:
            group = "waist"
        elif name in LEFT_ARM_JOINT_NAMES:
            group = "left_arm"
        else:
            group = "right_arm"

        # Match canonical suffix key
        stripped = name.replace("_joint", "")
        if stripped.startswith("left_"):
            key = stripped[len("left_") :]
        elif stripped.startswith("right_"):
            key = stripped[len("right_") :]
        else:
            key = stripped

        q_min, q_max, torque_lim, kp, kd = limits_by_name[key]
        # Mirror right shoulder_roll limits relative to left
        if name == "right_shoulder_roll_joint":
            q_min, q_max = -2.25, 1.59
        specs[name] = JointSpec(
            name=name,
            sdk_index=idx,
            group=group,
            q_min=q_min,
            q_max=q_max,
            torque_limit_nm=torque_lim,
            default_kp=kp,
            default_kd=kd,
        )
    return specs


G1_JOINT_SPECS: Dict[str, JointSpec] = _build_default_joint_specs()


# Simplified G1 upper-body kinematics (pelvis frame, meters & kg) for Phase 0 analytic FK/IK
# and dry-run fallback when MuJoCo binary is unavailable locally.
TORSO_ORIGIN_IN_PELVIS_M: np.ndarray = np.array([0.0, 0.0, 0.044], dtype=np.float64)
SHOULDER_OFFSET_IN_TORSO_M: Dict[ArmName, np.ndarray] = {
    "left": np.array([0.0, 0.145, 0.240], dtype=np.float64),
    "right": np.array([0.0, -0.145, 0.240], dtype=np.float64),
}
UPPER_ARM_LENGTH_M: float = 0.21
FOREARM_LENGTH_M: float = 0.19
WRIST_TO_EEF_LENGTH_M: float = 0.05  # 0.21 + 0.19 + 0.05 = 0.45 m reach

BASE_BODY_MASS_KG: float = 28.0
UPPER_ARM_MASS_KG: float = 1.6
FOREARM_MASS_KG: float = 1.1
HAND_MASS_KG: float = 0.5
TORSO_MASS_KG: float = 7.5


def get_arm_joint_names(arm: ArmName) -> Tuple[str, ...]:
    if arm == "left":
        return LEFT_ARM_JOINT_NAMES
    if arm == "right":
        return RIGHT_ARM_JOINT_NAMES
    raise ValueError(f"Unknown arm {arm!r}; expected 'left' or 'right'.")


def _rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def compute_torso_transform_pelvis(q: Mapping[str, float]) -> np.ndarray:
    """Compute torso_link 4x4 transform in pelvis frame from waist joint dict."""
    yaw = float(q.get("waist_yaw_joint", 0.0))
    roll = float(q.get("waist_roll_joint", 0.0))
    pitch = float(q.get("waist_pitch_joint", 0.0))
    R = _rot_z(yaw) @ _rot_x(roll) @ _rot_y(pitch)
    return _make_transform(R, TORSO_ORIGIN_IN_PELVIS_M.copy())


def compute_arm_fk_pelvis(
    arm: ArmName, q: Mapping[str, float]
) -> Dict[str, np.ndarray]:
    """Compute simplified forward kinematics for shoulder, elbow, wrist, and EEF in pelvis frame.

    At zero configuration, each arm hangs slightly forward/downward along ``-Z`` from
    its shoulder origin; negative shoulder pitch raises the arm forward toward ``+X``.
    """
    names = get_arm_joint_names(arm)
    q_sp = float(q.get(names[0], 0.0))  # shoulder_pitch (Y)
    q_sr = float(q.get(names[1], 0.0))  # shoulder_roll (X)
    q_sy = float(q.get(names[2], 0.0))  # shoulder_yaw (Z)
    q_el = float(q.get(names[3], 0.0))  # elbow (Y)
    q_wr = float(q.get(names[4], 0.0))  # wrist_roll (X)
    q_wp = float(q.get(names[5], 0.0))  # wrist_pitch (Y)
    q_wy = float(q.get(names[6], 0.0))  # wrist_yaw (Z)

    T_torso = compute_torso_transform_pelvis(q)
    T_shoulder = T_torso @ _make_transform(
        _rot_y(q_sp) @ _rot_x(q_sr) @ _rot_z(q_sy),
        SHOULDER_OFFSET_IN_TORSO_M[arm],
    )
    T_elbow = T_shoulder @ _make_transform(
        _rot_y(-q_el),
        np.array([0.0, 0.0, -UPPER_ARM_LENGTH_M], dtype=np.float64),
    )
    T_wrist = T_elbow @ _make_transform(
        _rot_x(q_wr) @ _rot_y(q_wp) @ _rot_z(q_wy),
        np.array([0.0, 0.0, -FOREARM_LENGTH_M], dtype=np.float64),
    )
    T_eef = T_wrist @ _make_transform(
        np.eye(3, dtype=np.float64),
        np.array([0.0, 0.0, -WRIST_TO_EEF_LENGTH_M], dtype=np.float64),
    )
    return {
        "torso": T_torso,
        "shoulder": T_shoulder,
        "elbow": T_elbow,
        "wrist": T_wrist,
        "eef": T_eef,
    }


class G1JointMapper:
    """Bijective canonical joint-name <-> Unitree SDK2 index mapper with S0 leg guard."""

    def __init__(self, specs: Mapping[str, JointSpec] = G1_JOINT_SPECS) -> None:
        self.specs: Dict[str, JointSpec] = dict(specs)
        self.name_to_index: Dict[str, int] = {
            name: spec.sdk_index for name, spec in self.specs.items()
        }
        self.index_to_name: Dict[int, str] = {
            spec.sdk_index: name for name, spec in self.specs.items()
        }
        self._leg_set = frozenset(LEG_JOINT_NAMES)
        self._upper_set = frozenset(UPPER_BODY_JOINT_NAMES)

    def get_index(self, joint_name: str) -> int:
        if joint_name not in self.name_to_index:
            raise KeyError(f"Unknown G1 joint name: {joint_name!r}")
        return self.name_to_index[joint_name]

    def get_name(self, sdk_index: int) -> str:
        if sdk_index not in self.index_to_name:
            raise KeyError(f"Unknown G1 SDK joint index: {sdk_index}")
        return self.index_to_name[sdk_index]

    def validate_upper_body_dict(self, q_dict: Mapping[str, float]) -> Dict[str, float]:
        """Validate a joint command dict strictly belongs to upper-body/waist joints."""
        cleaned: Dict[str, float] = {}
        for name, val in q_dict.items():
            if name in self._leg_set:
                raise LowerBodyIsolationError(
                    f"Forbidden leg joint {name!r} in upper-body command; "
                    "lower-body 12 DOF are isolated to S0 WBC."
                )
            if name not in self._upper_set:
                raise KeyError(f"Unknown G1 upper-body joint name: {name!r}")
            cleaned[name] = float(val)
        return cleaned

    def clamp_to_joint_limits(self, q_dict: Mapping[str, float]) -> Dict[str, float]:
        clamped: Dict[str, float] = {}
        for name, val in q_dict.items():
            spec = self.specs[name]
            clamped[name] = float(np.clip(val, spec.q_min, spec.q_max))
        return clamped

    def default_upper_body_pose(self) -> Dict[str, float]:
        return {name: 0.0 for name in UPPER_BODY_JOINT_NAMES}

    def pack_arm_sdk_array(
        self,
        q_dict: Mapping[str, float],
        weight: float = 1.0,
        size: int = ARM_SDK_BUFFER_SIZE,
    ) -> np.ndarray:
        """Pack validated upper-body joint targets and weight slot 29 into an SDK buffer."""
        if size <= ARM_SDK_WEIGHT_INDEX:
            raise ValueError(
                f"arm_sdk buffer size ({size}) must exceed weight index {ARM_SDK_WEIGHT_INDEX}."
            )
        if not (0.0 <= weight <= 1.0):
            raise ValueError(f"arm_sdk weight must be in [0.0, 1.0], got {weight}.")
        validated = self.validate_upper_body_dict(q_dict)
        arr = np.zeros(size, dtype=np.float64)
        for name, val in validated.items():
            arr[self.name_to_index[name]] = val
        arr[ARM_SDK_WEIGHT_INDEX] = float(weight)
        return arr

    def unpack_lowstate_array(
        self,
        q_array: Iterable[float],
        include_legs: bool = True,
    ) -> Dict[str, float]:
        """Unpack a raw LowState motor array into a name-keyed dictionary."""
        values = list(q_array)
        if len(values) < len(ALL_G1_29DOF_JOINTS):
            raise ValueError(
                f"Expected at least {len(ALL_G1_29DOF_JOINTS)} joint values, got {len(values)}."
            )
        names = ALL_G1_29DOF_JOINTS if include_legs else UPPER_BODY_JOINT_NAMES
        return {name: float(values[self.name_to_index[name]]) for name in names}

    def default_gains(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        kp = {name: self.specs[name].default_kp for name in UPPER_BODY_JOINT_NAMES}
        kd = {name: self.specs[name].default_kd for name in UPPER_BODY_JOINT_NAMES}
        return kp, kd


def list_all_leg_indices() -> List[int]:
    return [G1_JOINT_SPECS[n].sdk_index for n in LEG_JOINT_NAMES]
