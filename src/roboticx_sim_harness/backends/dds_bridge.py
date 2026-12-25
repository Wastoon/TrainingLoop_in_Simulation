"""Unified Unitree G1 DDS bridge (mock / sim_dds / real_g1) keyed by joint names."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

import numpy as np

from roboticx_sim_harness.backends.inspire_hand import InspireHandDriver
from roboticx_sim_harness.backends.wbc_guard import LowerBodyIsolationGuard
from roboticx_sim_harness.core.g1_specs import (
    ALL_G1_29DOF_JOINTS,
    ARM_SDK_WEIGHT_INDEX,
    ArmName,
    G1JointMapper,
    LEG_JOINT_NAMES,
    UPPER_BODY_JOINT_NAMES,
    compute_arm_fk_pelvis,
)
from roboticx_sim_harness.core.schemas import HandFeedback, HandPreset


class UnitreeSDKTransport(Protocol):
    """Transport abstraction for Unitree SDK2 DDS (real CycloneDDS or fake unit-test transport)."""

    def read_lowstate(self) -> Optional[Dict[str, Any]]:
        ...

    def publish_arm_sdk(
        self,
        q_target_by_index: Mapping[int, float],
        kp_by_index: Mapping[int, float],
        kd_by_index: Mapping[int, float],
        weight: float,
    ) -> None:
        ...

    def loco_move(self, vx: float, vy: float, vyaw: float) -> None:
        ...

    def loco_set_height_delta(self, delta_m: float) -> None:
        ...

    def publish_inspire_cmd(self, q_targets_12: List[float], topic: str) -> None:
        ...

    def read_inspire_state(self, topic: str) -> Optional[Dict[str, Any]]:
        ...


class RealUnitreeSDK2Transport:
    """Real Unitree SDK2 DDS transport (unitree_sdk2py + CycloneDDS on Linux GPU / real G1)."""

    def __init__(
        self,
        domain_id: int = 0,
        network_interface: str = "lo",
        lowstate_topic: str = "rt/lowstate",
        arm_sdk_topic: str = "rt/arm_sdk",
        inspire_cmd_topic: str = "rt/inspire/cmd",
        inspire_state_topic: str = "rt/inspire/state",
    ) -> None:
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore[import-not-found]
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import (  # type: ignore[import-not-found]
                unitree_hg_msg_dds__LowCmd_,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (  # type: ignore[import-not-found]
                LowCmd_,
                LowState_,
            )
            from unitree_sdk2py.utils.crc import CRC  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "unitree_sdk2py is required for real DDS transport but is not installed. "
                "Install Unitree SDK2 on the remote Linux GPU DevBox or real G1 host."
            ) from exc

        ChannelFactoryInitialize(domain_id, network_interface)
        self._lock = threading.Lock()
        self._latest_lowstate: Optional[Dict[str, Any]] = None
        self._latest_inspire_state: Optional[Dict[str, Any]] = None
        self._crc = CRC()
        self._low_cmd_factory = unitree_hg_msg_dds__LowCmd_
        self._leg_indices = frozenset(range(len(LEG_JOINT_NAMES)))

        self._arm_pub = ChannelPublisher(arm_sdk_topic, LowCmd_)
        self._arm_pub.Init()

        self._lowstate_sub = ChannelSubscriber(lowstate_topic, LowState_)
        self._lowstate_sub.Init(self._on_lowstate, 10)

        # Optional LocoClient for resident S0 WBC high-level velocity & crouch commands
        self._loco_client: Any = None
        try:
            from unitree_sdk2py.g1.loco.g1_loco_client import (  # type: ignore[import-not-found]
                LocoClient,
            )

            self._loco_client = LocoClient()
            self._loco_client.SetTimeout(1.0)
            self._loco_client.Init()
        except Exception:
            self._loco_client = None

        # Optional Inspire 5-finger hand DDS publisher/subscriber
        self._inspire_pub: Any = None
        self._inspire_sub: Any = None
        self._inspire_cmd_factory: Any = None
        try:
            from unitree_sdk2py.idl.default import (  # type: ignore[import-not-found]
                unitree_go_msg_dds__MotorCmds_,
            )
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import (  # type: ignore[import-not-found]
                MotorCmds_,
                MotorStates_,
            )

            self._inspire_cmd_factory = unitree_go_msg_dds__MotorCmds_
            self._inspire_pub = ChannelPublisher(inspire_cmd_topic, MotorCmds_)
            self._inspire_pub.Init()
            self._inspire_sub = ChannelSubscriber(inspire_state_topic, MotorStates_)
            self._inspire_sub.Init(self._on_inspire_state, 10)
        except Exception:
            self._inspire_pub = None
            self._inspire_sub = None

    def _on_lowstate(self, msg: Any) -> None:
        n_motors = len(ALL_G1_29DOF_JOINTS)
        q_list = [float(msg.motor_state[i].q) for i in range(n_motors)]
        dq_list = [float(msg.motor_state[i].dq) for i in range(n_motors)]
        tau_list = [float(msg.motor_state[i].tau_est) for i in range(n_motors)]
        rpy = tuple(float(v) for v in msg.imu_state.rpy[:3])
        with self._lock:
            self._latest_lowstate = {
                "timestamp_s": time.time(),
                "q_array": q_list,
                "dq_array": dq_list,
                "tau_array": tau_list,
                "pelvis_rpy": rpy,
            }

    def _on_inspire_state(self, msg: Any) -> None:
        n = min(12, len(msg.states))
        q = [float(msg.states[i].q) for i in range(n)]
        force = [float(msg.states[i].tau_est) for i in range(n)]
        with self._lock:
            self._latest_inspire_state = {"q": q, "force": force}

    def read_lowstate(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._latest_lowstate) if self._latest_lowstate is not None else None

    def publish_arm_sdk(
        self,
        q_target_by_index: Mapping[int, float],
        kp_by_index: Mapping[int, float],
        kd_by_index: Mapping[int, float],
        weight: float,
    ) -> None:
        cmd = self._low_cmd_factory()
        # Hard S0 lower-body isolation: never write leg indices 0-11
        for idx, q_val in q_target_by_index.items():
            if idx in self._leg_indices:
                raise PermissionError(f"Blocked forbidden write to S0 leg index {idx}.")
            motor = cmd.motor_cmd[idx]
            motor.mode = 1
            motor.q = float(q_val)
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = float(kp_by_index.get(idx, 40.0))
            motor.kd = float(kd_by_index.get(idx, 2.0))
        # Slot 29 controls rt/arm_sdk blending weight in [0, 1]
        cmd.motor_cmd[ARM_SDK_WEIGHT_INDEX].q = float(max(0.0, min(1.0, weight)))
        cmd.crc = self._crc.Crc(cmd)
        self._arm_pub.Write(cmd)

    def loco_move(self, vx: float, vy: float, vyaw: float) -> None:
        if self._loco_client is None:
            raise RuntimeError("LocoClient unavailable; ensure G1 sport service is running.")
        self._loco_client.Move(float(vx), float(vy), float(vyaw))

    def loco_set_height_delta(self, delta_m: float) -> None:
        if self._loco_client is None:
            raise RuntimeError("LocoClient unavailable; ensure G1 sport service is running.")
        if hasattr(self._loco_client, "SetStandHeight"):
            self._loco_client.SetStandHeight(0.79 + float(delta_m))

    def publish_inspire_cmd(self, q_targets_12: List[float], topic: str) -> None:
        del topic
        if self._inspire_pub is None or self._inspire_cmd_factory is None:
            raise RuntimeError("Inspire hand DDS publisher unavailable (rt/inspire/cmd).")
        msg = self._inspire_cmd_factory()
        for i in range(min(12, len(q_targets_12))):
            msg.cmds[i].q = float(max(0.0, min(1.0, q_targets_12[i])))
            msg.cmds[i].dq = 0.0
            msg.cmds[i].tau = 0.0
        self._inspire_pub.Write(msg)

    def read_inspire_state(self, topic: str) -> Optional[Dict[str, Any]]:
        del topic
        with self._lock:
            return (
                dict(self._latest_inspire_state)
                if self._latest_inspire_state is not None
                else None
            )


class UnitreeDDSBridge:
    """Wraps ``rt/lowstate``, ``rt/arm_sdk``, ``LocoClient``, and Inspire 5-finger hands."""

    def __init__(
        self,
        mode: str = "mock",
        domain_id: int = 0,
        network_interface: str = "lo",
        lowstate_topic: str = "rt/lowstate",
        arm_sdk_topic: str = "rt/arm_sdk",
        sport_state_topic: str = "rt/sportmodestate",
        inspire_cmd_topic: str = "rt/inspire/cmd",
        inspire_state_topic: str = "rt/inspire/state",
        control_hz: float = 50.0,
        mapper: Optional[G1JointMapper] = None,
        sdk_transport: Optional[UnitreeSDKTransport] = None,
    ) -> None:
        if mode not in ("mock", "sim_dds", "real_g1"):
            raise ValueError(f"Unsupported DDS mode: {mode!r}")
        self.mode = mode
        self.domain_id = int(domain_id)
        self.network_interface = network_interface
        self.lowstate_topic = lowstate_topic
        self.arm_sdk_topic = arm_sdk_topic
        self.sport_state_topic = sport_state_topic
        self.inspire_cmd_topic = inspire_cmd_topic
        self.inspire_state_topic = inspire_state_topic
        self.control_hz = float(control_hz)

        self.mapper = mapper or G1JointMapper()
        self.wbc_guard = LowerBodyIsolationGuard(mapper=self.mapper)
        self.default_kp, self.default_kd = self.mapper.default_gains()

        self._sdk_transport: Optional[UnitreeSDKTransport] = sdk_transport
        self._sdk_initialized: bool = False
        if self.mode in ("sim_dds", "real_g1"):
            if self._sdk_transport is None:
                self._sdk_transport = RealUnitreeSDK2Transport(
                    domain_id=self.domain_id,
                    network_interface=self.network_interface,
                    lowstate_topic=self.lowstate_topic,
                    arm_sdk_topic=self.arm_sdk_topic,
                    inspire_cmd_topic=self.inspire_cmd_topic,
                    inspire_state_topic=self.inspire_state_topic,
                )
            self._sdk_initialized = True

        self.hand_driver = InspireHandDriver(
            mode=self.mode,
            cmd_topic=self.inspire_cmd_topic,
            state_topic=self.inspire_state_topic,
            sdk_transport=self._sdk_transport,
        )

        # Internal state (for mock plant & telemetry tracking)
        self._q: Dict[str, float] = {name: 0.0 for name in ALL_G1_29DOF_JOINTS}
        self._dq: Dict[str, float] = {name: 0.0 for name in ALL_G1_29DOF_JOINTS}
        self._tau: Dict[str, float] = {name: 0.0 for name in ALL_G1_29DOF_JOINTS}
        self._arm_sdk_weight: float = 0.0
        self._last_cmd_buffer: np.ndarray = self.mapper.pack_arm_sdk_array(
            self.mapper.default_upper_body_pose(), weight=0.0
        )
        self._last_tracking_metrics: Dict[str, Any] = {}
        self._pelvis_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._s0_wbc_active: bool = True
        self._base_pose_2d: List[float] = [0.0, 0.0, 0.0]
        self._torso_height_delta_m: float = 0.0
        self._mock_contact_walls: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        self._mock_force_override_n: Dict[str, float] = {}

    @property
    def arm_sdk_weight(self) -> float:
        return self._arm_sdk_weight

    @property
    def last_cmd_buffer(self) -> np.ndarray:
        return self._last_cmd_buffer.copy()

    @property
    def last_tracking_metrics(self) -> Dict[str, Any]:
        return dict(self._last_tracking_metrics)

    def _sync_from_sdk_lowstate(self) -> None:
        if self._sdk_transport is None:
            return
        raw = self._sdk_transport.read_lowstate()
        if raw is None:
            return
        if "q_array" in raw:
            self._q = self.mapper.unpack_lowstate_array(raw["q_array"], include_legs=True)
        if "dq_array" in raw:
            self._dq = self.mapper.unpack_lowstate_array(raw["dq_array"], include_legs=True)
        if "tau_array" in raw:
            self._tau = self.mapper.unpack_lowstate_array(raw["tau_array"], include_legs=True)
        if "pelvis_rpy" in raw:
            rpy = raw["pelvis_rpy"]
            self._pelvis_rpy = (float(rpy[0]), float(rpy[1]), float(rpy[2]))

    def get_lowstate(self) -> Dict[str, Any]:
        """Read current robot state keyed strictly by canonical joint names."""
        if self.mode in ("sim_dds", "real_g1"):
            self._sync_from_sdk_lowstate()
        return {
            "timestamp_s": time.time(),
            "mode": self.mode,
            "q": dict(self._q),
            "dq": dict(self._dq),
            "tau": dict(self._tau),
            "upper_body_q": {n: self._q[n] for n in UPPER_BODY_JOINT_NAMES},
            "upper_body_dq": {n: self._dq[n] for n in UPPER_BODY_JOINT_NAMES},
            "upper_body_tau": {n: self._tau[n] for n in UPPER_BODY_JOINT_NAMES},
            "leg_q": {n: self._q[n] for n in LEG_JOINT_NAMES},
            "arm_sdk_weight": self._arm_sdk_weight,
            "arm_sdk_weight_index": ARM_SDK_WEIGHT_INDEX,
            "s0_wbc_active": self._s0_wbc_active,
            "pelvis_rpy": self._pelvis_rpy,
            "base_pose_2d": (
                self._base_pose_2d[0],
                self._base_pose_2d[1],
                self._base_pose_2d[2],
            ),
            "torso_height_delta_m": self._torso_height_delta_m,
            "hand_states": self.hand_driver.get_all_hand_states(),
        }

    def set_mock_state(
        self,
        q: Optional[Mapping[str, float]] = None,
        dq: Optional[Mapping[str, float]] = None,
    ) -> None:
        if self.mode != "mock":
            raise RuntimeError("set_mock_state is only available in mode='mock'.")
        if q is not None:
            for name, val in q.items():
                self.mapper.get_index(name)
                self._q[name] = float(val)
        if dq is not None:
            for name, val in dq.items():
                self.mapper.get_index(name)
                self._dq[name] = float(val)

    def _publish_sdk_upper_body(
        self,
        q_dict: Mapping[str, float],
        kp_map: Mapping[str, float],
        kd_map: Mapping[str, float],
        weight: float,
    ) -> None:
        assert self._sdk_transport is not None
        q_idx = {self.mapper.get_index(n): float(v) for n, v in q_dict.items()}
        kp_idx = {self.mapper.get_index(n): float(kp_map[n]) for n in q_dict}
        kd_idx = {self.mapper.get_index(n): float(kd_map[n]) for n in q_dict}
        self._sdk_transport.publish_arm_sdk(q_idx, kp_idx, kd_idx, weight=weight)
        self._sync_from_sdk_lowstate()

    def _step_mock_plant(
        self,
        q_des: Mapping[str, float],
        kp_map: Mapping[str, float],
        kd_map: Mapping[str, float],
        dt_s: float,
        weight: float,
        substeps: int = 10,
    ) -> None:
        sub_dt = dt_s / max(1, substeps)
        for _ in range(substeps):
            for name, target in q_des.items():
                spec = self.mapper.specs[name]
                kp = kp_map[name]
                kd = kd_map[name]
                err = target - self._q[name]
                tau_raw = weight * (kp * err - kd * self._dq[name])
                tau = max(-spec.torque_limit_nm, min(spec.torque_limit_nm, tau_raw))
                inertia = 0.08 if spec.group == "waist" else 0.03
                damping = 0.35
                ddq = (tau - damping * self._dq[name]) / inertia
                self._dq[name] += ddq * sub_dt
                self._q[name] += self._dq[name] * sub_dt
                self._tau[name] = tau

    def send_upper_body_target(
        self,
        q_target: Mapping[str, float],
        duration_s: float = 1.0,
        kp_override: Optional[Mapping[str, float]] = None,
        kd_override: Optional[Mapping[str, float]] = None,
        control_hz: Optional[float] = None,
        target_weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Linearly interpolate upper-body targets at 50 Hz via ``rt/arm_sdk``."""
        validated = self.mapper.validate_upper_body_dict(q_target)
        clamped = self.mapper.clamp_to_joint_limits(validated)
        if duration_s <= 0.0:
            raise ValueError("duration_s must be > 0.")

        hz = float(control_hz or self.control_hz)
        dt_s = 1.0 / hz
        steps = max(1, int(math.ceil(duration_s * hz)))

        kp_map = dict(self.default_kp)
        kd_map = dict(self.default_kd)
        if kp_override:
            kp_map.update(self.mapper.validate_upper_body_dict(kp_override))
        if kd_override:
            kd_map.update(self.mapper.validate_upper_body_dict(kd_override))

        if self.mode in ("sim_dds", "real_g1"):
            self._sync_from_sdk_lowstate()

        start_q = {name: self._q[name] for name in clamped}
        max_abs_err = 0.0
        sq_errors: List[float] = []
        per_joint_max_err: Dict[str, float] = {name: 0.0 for name in clamped}

        for step_idx in range(1, steps + 1):
            alpha = step_idx / steps
            interp = {
                name: start_q[name] + alpha * (clamped[name] - start_q[name])
                for name in clamped
            }
            next_weight = self.wbc_guard.clamp_weight_step(
                target_weight=target_weight,
                prev_weight=self._arm_sdk_weight,
                dt_s=dt_s,
            )
            self.wbc_guard.validate_command(
                interp, next_weight, self._arm_sdk_weight, dt_s
            )
            self._arm_sdk_weight = next_weight
            self._last_cmd_buffer = self.mapper.pack_arm_sdk_array(
                interp, weight=next_weight
            )

            if self.mode == "mock":
                self._step_mock_plant(
                    q_des=interp,
                    kp_map=kp_map,
                    kd_map=kd_map,
                    dt_s=dt_s,
                    weight=max(next_weight, 0.2),
                )
            else:
                self._publish_sdk_upper_body(interp, kp_map, kd_map, weight=next_weight)

            for name, des in interp.items():
                err = abs(des - self._q[name])
                if err > max_abs_err:
                    max_abs_err = err
                if err > per_joint_max_err[name]:
                    per_joint_max_err[name] = err
                sq_errors.append(err * err)

        if self.mode == "mock":
            for _ in range(10):
                self._step_mock_plant(
                    q_des=clamped,
                    kp_map=kp_map,
                    kd_map=kd_map,
                    dt_s=dt_s,
                    weight=max(self._arm_sdk_weight, 1.0 if target_weight > 0 else 0.0),
                )

        rms_err = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0
        final_max_err = max(
            (abs(clamped[name] - self._q[name]) for name in clamped), default=0.0
        )
        metrics = {
            "steps": steps,
            "control_hz": hz,
            "duration_s": duration_s,
            "max_abs_error_rad": max_abs_err,
            "final_max_error_rad": final_max_err,
            "rms_error_rad": rms_err,
            "per_joint_max_error_rad": per_joint_max_err,
            "arm_sdk_weight": self._arm_sdk_weight,
        }
        self._last_tracking_metrics = metrics
        return metrics

    def follow_upper_body_trajectory(
        self,
        waypoints: List[Dict[str, float]],
        dt_s: float = 0.02,
        kp_override: Optional[Mapping[str, float]] = None,
        kd_override: Optional[Mapping[str, float]] = None,
        target_weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Track a dense upper-body joint trajectory sampled at ``dt_s`` (default 50 Hz)."""
        if not waypoints:
            raise ValueError("waypoints must not be empty.")
        kp_map = dict(self.default_kp)
        kd_map = dict(self.default_kd)
        if kp_override:
            kp_map.update(self.mapper.validate_upper_body_dict(kp_override))
        if kd_override:
            kd_map.update(self.mapper.validate_upper_body_dict(kd_override))

        max_abs_err = 0.0
        sq_errors: List[float] = []
        per_joint_max_err: Dict[str, float] = {}

        for wp in waypoints:
            validated = self.mapper.clamp_to_joint_limits(
                self.mapper.validate_upper_body_dict(wp)
            )
            next_weight = self.wbc_guard.clamp_weight_step(
                target_weight=target_weight,
                prev_weight=self._arm_sdk_weight,
                dt_s=dt_s,
            )
            self.wbc_guard.validate_command(
                validated, next_weight, self._arm_sdk_weight, dt_s
            )
            self._arm_sdk_weight = next_weight
            self._last_cmd_buffer = self.mapper.pack_arm_sdk_array(
                validated, weight=next_weight
            )
            if self.mode == "mock":
                self._step_mock_plant(
                    q_des=validated,
                    kp_map=kp_map,
                    kd_map=kd_map,
                    dt_s=dt_s,
                    weight=target_weight,
                )
            else:
                self._publish_sdk_upper_body(validated, kp_map, kd_map, weight=next_weight)

            for name, des in validated.items():
                err = abs(des - self._q[name])
                if err > max_abs_err:
                    max_abs_err = err
                if err > per_joint_max_err.get(name, 0.0):
                    per_joint_max_err[name] = err
                sq_errors.append(err * err)

        rms_err = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0
        metrics = {
            "steps": len(waypoints),
            "control_hz": round(1.0 / dt_s, 2),
            "duration_s": round(len(waypoints) * dt_s, 4),
            "max_abs_error_rad": max_abs_err,
            "rms_error_rad": rms_err,
            "per_joint_max_error_rad": per_joint_max_err,
            "arm_sdk_weight": self._arm_sdk_weight,
        }
        self._last_tracking_metrics = metrics
        return metrics

    def walk_relative_s0(
        self,
        dx_m: float,
        dy_m: float,
        dyaw_rad: float = 0.0,
        max_linear_speed_mps: float = 0.4,
        max_yaw_speed_rps: float = 0.5,
    ) -> Dict[str, float]:
        """Delegate high-level relative displacement to resident S0 WBC (never touches legs 0-11)."""
        if abs(dx_m) > 3.0 or abs(dy_m) > 3.0:
            raise ValueError(
                f"walk_relative_s0 step ({dx_m:.2f}, {dy_m:.2f}) exceeds safety bound 3.0 m."
            )
        dist = math.hypot(dx_m, dy_m)
        lin_spd = max(0.05, min(0.8, float(max_linear_speed_mps)))
        yaw_spd = max(0.05, min(1.0, float(max_yaw_speed_rps)))
        est_duration = max(dist / lin_spd, abs(dyaw_rad) / yaw_spd, 0.2)

        if self.mode in ("sim_dds", "real_g1") and self._sdk_transport is not None:
            vx = max(-lin_spd, min(lin_spd, float(dx_m) / est_duration))
            vy = max(-lin_spd, min(lin_spd, float(dy_m) / est_duration))
            vyaw = max(-yaw_spd, min(yaw_spd, float(dyaw_rad) / est_duration))
            self._sdk_transport.loco_move(vx, vy, vyaw)

        yaw = self._base_pose_2d[2]
        c, s = math.cos(yaw), math.sin(yaw)
        self._base_pose_2d[0] += c * float(dx_m) - s * float(dy_m)
        self._base_pose_2d[1] += s * float(dx_m) + c * float(dy_m)
        self._base_pose_2d[2] += float(dyaw_rad)
        return {
            "x_m": self._base_pose_2d[0],
            "y_m": self._base_pose_2d[1],
            "yaw_rad": self._base_pose_2d[2],
            "estimated_duration_s": round(est_duration, 4),
        }

    def set_torso_height_delta_s0(self, delta_m: float) -> float:
        """Adjust S0 WBC crouch height offset strictly within [-0.15, 0.0] m."""
        d = float(delta_m)
        if not (-0.15 <= d <= 0.0):
            raise ValueError(
                f"torso_height_delta_m must be within [-0.15, 0.0] m, got {d}."
            )
        if self.mode in ("sim_dds", "real_g1") and self._sdk_transport is not None:
            self._sdk_transport.loco_set_height_delta(d)
        self._torso_height_delta_m = d
        return self._torso_height_delta_m

    def set_hand(
        self,
        arm: ArmName,
        preset: HandPreset = "open",
        width_m: Optional[float] = None,
        torque_limit_nm: float = 3.0,
    ) -> HandFeedback:
        """Control Inspire 5-finger hand preset / aperture & torque limit."""
        return self.hand_driver.command_preset(
            arm=arm, preset=preset, width_m=width_m, torque_limit_nm=torque_limit_nm
        )

    def set_mock_hand_contact(
        self,
        arm: ArmName,
        in_contact: bool,
        slip_detected: bool = False,
        force_n: float = 0.0,
    ) -> None:
        self.hand_driver.set_mock_contact(
            arm=arm, in_contact=in_contact, slip_detected=slip_detected, force_n=force_n
        )

    def set_mock_contact_wall(
        self,
        arm: ArmName,
        wall_point_pelvis: List[float],
        wall_normal_pelvis: List[float],
        stiffness_n_per_m: float = 1500.0,
    ) -> None:
        if self.mode != "mock":
            raise RuntimeError("set_mock_contact_wall is only available in mode='mock'.")
        pt = np.asarray(wall_point_pelvis, dtype=np.float64)
        n = np.asarray(wall_normal_pelvis, dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        self._mock_contact_walls[arm] = (pt, n, float(stiffness_n_per_m))

    def clear_mock_contact_wall(self, arm: Optional[ArmName] = None) -> None:
        if arm is None:
            self._mock_contact_walls.clear()
            self._mock_force_override_n.clear()
        else:
            self._mock_contact_walls.pop(arm, None)
            self._mock_force_override_n.pop(arm, None)

    def get_eef_force_n(self, arm: ArmName) -> float:
        if arm in self._mock_force_override_n:
            return float(self._mock_force_override_n[arm])
        if arm in self._mock_contact_walls:
            pt, normal, stiffness = self._mock_contact_walls[arm]
            eef_pos = compute_arm_fk_pelvis(arm, self._q)["eef"][:3, 3]
            signed_dist = float(np.dot(eef_pos - pt, normal))
            if signed_dist < 0.0:
                return float(-signed_dist * stiffness)
        return 0.0

    def step_upper_body_waypoint(
        self,
        q_target: Mapping[str, float],
        dt_s: float = 0.02,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        target_weight: float = 1.0,
        substeps: int = 10,
    ) -> Dict[str, float]:
        """Execute a single incremental upper-body control tick with optional compliance scaling."""
        validated = self.mapper.clamp_to_joint_limits(
            self.mapper.validate_upper_body_dict(q_target)
        )
        next_weight = self.wbc_guard.clamp_weight_step(
            target_weight=target_weight,
            prev_weight=self._arm_sdk_weight,
            dt_s=dt_s,
        )
        self.wbc_guard.validate_command(
            validated, next_weight, self._arm_sdk_weight, dt_s
        )
        self._arm_sdk_weight = next_weight
        self._last_cmd_buffer = self.mapper.pack_arm_sdk_array(
            validated, weight=next_weight
        )
        kp_map = {n: self.default_kp[n] * float(kp_scale) for n in self.default_kp}
        kd_map = {n: self.default_kd[n] * float(kd_scale) for n in self.default_kd}
        if self.mode == "mock":
            self._step_mock_plant(
                q_des=validated,
                kp_map=kp_map,
                kd_map=kd_map,
                dt_s=dt_s,
                weight=max(next_weight, 0.2),
                substeps=substeps,
            )
        else:
            self._publish_sdk_upper_body(validated, kp_map, kd_map, weight=next_weight)
        return {n: self._q[n] for n in validated}
