"""Inspire 5-finger dexterous hand (RH56DFX, 6 DOF/hand, 12 DOF bilateral) DDS driver."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from roboticx_sim_harness.core.g1_specs import ArmName
from roboticx_sim_harness.core.schemas import HandFeedback, HandPreset

# Standard Unitree G1 + Inspire RH56DFX finger order (0.0=closed, 1.0=open)
INSPIRE_FINGER_NAMES: Tuple[str, ...] = (
    "pinky",
    "ring",
    "middle",
    "index",
    "thumb_bend",
    "thumb_rot",
)

# Bilateral 12-DOF layout on rt/inspire/cmd & rt/inspire/state:
# right hand occupies indices 0..5, left hand occupies indices 6..11.
INSPIRE_RIGHT_OFFSET: int = 0
INSPIRE_LEFT_OFFSET: int = 6
INSPIRE_TOTAL_DOF: int = 12

# Preset normalized finger positions (pinky, ring, middle, index, thumb_bend, thumb_rot)
INSPIRE_PRESET_TARGETS: Dict[HandPreset, Tuple[float, ...]] = {
    "open": (1.0, 1.0, 1.0, 1.0, 1.0, 0.2),
    "close": (0.0, 0.0, 0.0, 0.0, 0.0, 0.8),
    "pinch": (0.9, 0.9, 0.9, 0.25, 0.25, 0.95),
    "power_grasp": (0.15, 0.15, 0.15, 0.15, 0.20, 0.85),
    "point": (0.05, 0.05, 0.05, 1.0, 0.30, 0.50),
    "hook": (0.35, 0.35, 0.35, 0.35, 0.90, 0.20),
}

INSPIRE_PRESET_APERTURES_M: Dict[HandPreset, float] = {
    "open": 0.085,
    "close": 0.005,
    "pinch": 0.025,
    "power_grasp": 0.045,
    "point": 0.015,
    "hook": 0.035,
}


class InspireHandDriver:
    """Controls bilateral Inspire 5-finger hands over mock or Unitree SDK2 DDS transport."""

    def __init__(
        self,
        mode: str = "mock",
        cmd_topic: str = "rt/inspire/cmd",
        state_topic: str = "rt/inspire/state",
        sdk_transport: Optional[Any] = None,
        contact_force_threshold_n: float = 0.5,
        slip_delta_threshold: float = 0.08,
    ) -> None:
        if mode not in ("mock", "sim_dds", "real_g1"):
            raise ValueError(f"Unsupported Inspire hand mode: {mode!r}")
        self.mode = mode
        self.cmd_topic = cmd_topic
        self.state_topic = state_topic
        self._sdk_transport = sdk_transport
        self.contact_force_threshold_n = float(contact_force_threshold_n)
        self.slip_delta_threshold = float(slip_delta_threshold)

        # Bilateral normalized joint targets & states (12 floats: 0..5 right, 6..11 left)
        self._targets_12: List[float] = list(INSPIRE_PRESET_TARGETS["open"]) * 2
        self._positions_12: List[float] = list(self._targets_12)
        self._forces_12: List[float] = [0.0] * INSPIRE_TOTAL_DOF
        self._prev_positions_12: List[float] = list(self._positions_12)
        self._hand_states: Dict[str, HandFeedback] = {
            "left": HandFeedback(arm="left", preset="open", aperture_m=0.085),
            "right": HandFeedback(arm="right", preset="open", aperture_m=0.085),
        }

    @staticmethod
    def _arm_offset(arm: ArmName) -> int:
        if arm == "right":
            return INSPIRE_RIGHT_OFFSET
        if arm == "left":
            return INSPIRE_LEFT_OFFSET
        raise ValueError(f"Unknown arm {arm!r}; expected 'left' or 'right'.")

    def _width_to_finger_targets(self, width_m: float) -> Tuple[float, ...]:
        norm = max(0.0, min(1.0, float(width_m) / 0.085))
        return (norm, norm, norm, norm, max(0.1, norm), 0.8 - 0.6 * norm)

    def command_preset(
        self,
        arm: ArmName,
        preset: HandPreset = "open",
        width_m: Optional[float] = None,
        torque_limit_nm: float = 3.0,
    ) -> HandFeedback:
        if preset not in INSPIRE_PRESET_TARGETS:
            raise ValueError(f"Unsupported Inspire preset: {preset!r}")
        offset = self._arm_offset(arm)
        clamped_torque = max(0.1, min(10.0, float(torque_limit_nm)))

        if width_m is not None:
            aperture = max(0.0, min(0.095, float(width_m)))
            targets = self._width_to_finger_targets(aperture)
        else:
            aperture = INSPIRE_PRESET_APERTURES_M[preset]
            targets = INSPIRE_PRESET_TARGETS[preset]

        for i, val in enumerate(targets):
            self._targets_12[offset + i] = float(max(0.0, min(1.0, val)))

        if self.mode in ("sim_dds", "real_g1") and self._sdk_transport is not None:
            self._sdk_transport.publish_inspire_cmd(list(self._targets_12), self.cmd_topic)
            fb = self.get_hand_feedback(arm)
            fb = fb.model_copy(
                update={
                    "preset": preset,
                    "aperture_m": round(aperture, 4),
                    "torque_limit_nm": round(clamped_torque, 3),
                }
            )
            self._hand_states[arm] = fb
            return fb

        # Mock mode updates simulated positions instantaneously & clears contact when opening
        self._prev_positions_12[offset : offset + 6] = self._positions_12[offset : offset + 6]
        self._positions_12[offset : offset + 6] = self._targets_12[offset : offset + 6]
        prev = self._hand_states[arm]
        in_contact = prev.is_in_contact if preset != "open" else False
        slip = prev.slip_detected if preset != "open" else False
        applied_force = prev.applied_force_n if (preset != "open" and in_contact) else 0.0
        fb = HandFeedback(
            arm=arm,
            preset=preset,
            aperture_m=round(aperture, 4),
            applied_force_n=round(applied_force, 3),
            torque_limit_nm=round(clamped_torque, 3),
            is_in_contact=in_contact,
            slip_detected=slip,
        )
        self._hand_states[arm] = fb
        return fb

    def get_hand_feedback(self, arm: ArmName) -> HandFeedback:
        offset = self._arm_offset(arm)
        if self.mode in ("sim_dds", "real_g1") and self._sdk_transport is not None:
            state = self._sdk_transport.read_inspire_state(self.state_topic)
            if state is not None:
                pos_list = list(state.get("q", self._positions_12))
                force_list = list(state.get("force", self._forces_12))
                if len(pos_list) >= INSPIRE_TOTAL_DOF:
                    self._prev_positions_12 = list(self._positions_12)
                    self._positions_12 = [float(v) for v in pos_list[:INSPIRE_TOTAL_DOF]]
                if len(force_list) >= INSPIRE_TOTAL_DOF:
                    self._forces_12 = [float(v) for v in force_list[:INSPIRE_TOTAL_DOF]]

                arm_forces = self._forces_12[offset : offset + 6]
                max_force = max((abs(f) for f in arm_forces), default=0.0)
                in_contact = max_force >= self.contact_force_threshold_n
                max_drift = max(
                    abs(self._positions_12[offset + i] - self._prev_positions_12[offset + i])
                    for i in range(6)
                )
                slip = bool(in_contact and max_drift >= self.slip_delta_threshold)
                prev = self._hand_states[arm]
                avg_open = sum(self._positions_12[offset : offset + 4]) / 4.0
                fb = prev.model_copy(
                    update={
                        "aperture_m": round(max(0.0, min(0.095, avg_open * 0.085)), 4),
                        "applied_force_n": round(max_force, 3),
                        "is_in_contact": in_contact,
                        "slip_detected": slip,
                    }
                )
                self._hand_states[arm] = fb
                return fb
        return self._hand_states[arm].model_copy(deep=True)

    def get_finger_targets(self, arm: ArmName) -> Dict[str, float]:
        offset = self._arm_offset(arm)
        return {
            name: round(self._targets_12[offset + i], 4)
            for i, name in enumerate(INSPIRE_FINGER_NAMES)
        }

    def get_all_hand_states(self) -> Dict[str, HandFeedback]:
        return {
            "left": self.get_hand_feedback("left"),
            "right": self.get_hand_feedback("right"),
        }

    def set_mock_contact(
        self,
        arm: ArmName,
        in_contact: bool,
        slip_detected: bool = False,
        force_n: float = 0.0,
    ) -> None:
        if self.mode != "mock":
            raise RuntimeError("set_mock_contact is only available in mode='mock'.")
        prev = self._hand_states[arm]
        offset = self._arm_offset(arm)
        per_finger = float(force_n) if in_contact else 0.0
        for i in range(4):
            self._forces_12[offset + i] = per_finger
        self._hand_states[arm] = prev.model_copy(
            update={
                "is_in_contact": bool(in_contact),
                "slip_detected": bool(slip_detected),
                "applied_force_n": float(force_n),
            }
        )
