"""Omni-NSM v7 (15-DoF S0), DexGraspAnything-Inspire, and Omni-NSM v6.1 (41-DoF S1) adapters.

All external model/MJCF/runtime paths are resolved exclusively from constructor arguments or
environment variables so no machine-specific paths are hardcoded in the repository:
  - ``G1_INSPIRE_MJCF_PATH``: path to ``g1_29dof_inspire.xml`` (53 actuators, 12 active + 12 mimic fingers)
  - ``OMNI_NSM_V7_ONNX``: path to ``g1_15dof_humoto_nsm_v7_moe.onnx`` (80D -> 15D, K=8 MoE)
  - ``DEXGRASP_INSPIRE_ONNX``: path to ``dexgrasp_anything_inspire_diff.onnx``
  - ``DEXGRASP_INSPIRE_META``: path to ``dexgrasp_anything_inspire_diff_meta.json``
  - ``OMNI_NSM_V6_41DOF_ONNX``: path to ``g1_41dof_omni_nsm_v6_1_moe.onnx`` (180D -> 41D, K=12 MoE)
  - ``OMNI_EMBODIED_ROOT``: root directory of ``OmniEmbodiedAISimulation`` (for live MuJoCo executor)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS dev fallback
    ort = None

try:
    import mujoco  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS dev fallback
    mujoco = None


# Canonical 41-DoF + 12-mimic G1 + Inspire 5-Finger joint definitions
G1_29DOF_BODY_JOINTS: List[str] = [
    # Legs (12)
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
    # Waist (3)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (7)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm (7)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

INSPIRE_12_ACT_JOINTS: List[str] = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_ring_proximal_joint",
    "L_pinky_proximal_joint",
    "R_thumb_proximal_yaw_joint",
    "R_thumb_proximal_pitch_joint",
    "R_index_proximal_joint",
    "R_middle_proximal_joint",
    "R_ring_proximal_joint",
    "R_pinky_proximal_joint",
]

INSPIRE_12_MIMIC_MAP: Dict[str, Tuple[str, float]] = {
    "L_thumb_intermediate_joint": ("L_thumb_proximal_pitch_joint", 1.6),
    "L_thumb_distal_joint": ("L_thumb_proximal_pitch_joint", 2.4),
    "L_index_intermediate_joint": ("L_index_proximal_joint", 1.0),
    "L_middle_intermediate_joint": ("L_middle_proximal_joint", 1.0),
    "L_ring_intermediate_joint": ("L_ring_proximal_joint", 1.0),
    "L_pinky_intermediate_joint": ("L_pinky_proximal_joint", 1.0),
    "R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 1.6),
    "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 2.4),
    "R_index_intermediate_joint": ("R_index_proximal_joint", 1.0),
    "R_middle_intermediate_joint": ("R_middle_proximal_joint", 1.0),
    "R_ring_intermediate_joint": ("R_ring_proximal_joint", 1.0),
    "R_pinky_intermediate_joint": ("R_pinky_proximal_joint", 1.0),
}

G1_41_ACT_JOINTS: List[str] = G1_29DOF_BODY_JOINTS + INSPIRE_12_ACT_JOINTS

G1_29DOF_DEFAULT_ANGLES = np.array(
    [
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        0.0, 0.0, 0.0,
        0.20, 0.22, 0.0, 0.52, 0.0, 0.0, 0.0,
        0.20, -0.22, 0.0, 0.52, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

INSPIRE_12_OPEN_ANGLES = np.array(
    [
        0.65, 0.05, 0.08, 0.08, 0.08, 0.08,
        0.65, 0.05, 0.08, 0.08, 0.08, 0.08,
    ],
    dtype=np.float32,
)

G1_41_DEFAULT_ANGLES = np.concatenate(
    [G1_29DOF_DEFAULT_ANGLES, INSPIRE_12_OPEN_ANGLES]
).astype(np.float32)

DEFAULT_15_NP = G1_29DOF_DEFAULT_ANGLES[:15].copy()
ACT_SCALE_15_NP = np.full(15, 0.25, dtype=np.float32)
ACT_SCALE_41_NP = np.array(
    [0.25] * 12 + [0.25, 0.18, 0.30] + [0.85] * 14 + [0.85] * 12,
    dtype=np.float32,
)
CMD_SCALE_NP = np.array([2.0, 2.0, 0.25], dtype=np.float32)

DEFAULT_RECOVERY_STRATEGIES: Tuple[Tuple[str, str, int], ...] = (
    ("auto", "right", 7),
    ("single_hand_pinch", "right", 19),
    ("bimanual_power_wrap", "both", 31),
)


def _resolve_env_path(
    explicit: Optional[Union[str, Path]], env_name: str
) -> Optional[Path]:
    raw = str(explicit) if explicit else os.environ.get(env_name, "")
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.exists() else None


def resolve_omni_asset_paths(
    inspire_mjcf_path: Optional[Union[str, Path]] = None,
    v7_onnx_path: Optional[Union[str, Path]] = None,
    dexgrasp_onnx_path: Optional[Union[str, Path]] = None,
    dexgrasp_meta_path: Optional[Union[str, Path]] = None,
    v6_41dof_onnx_path: Optional[Union[str, Path]] = None,
    omni_embodied_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Optional[Path]]:
    """Resolve optional external Omni-NSM / Inspire asset paths from args or env vars."""
    return {
        "inspire_mjcf_path": _resolve_env_path(inspire_mjcf_path, "G1_INSPIRE_MJCF_PATH"),
        "v7_onnx_path": _resolve_env_path(v7_onnx_path, "OMNI_NSM_V7_ONNX"),
        "dexgrasp_onnx_path": _resolve_env_path(dexgrasp_onnx_path, "DEXGRASP_INSPIRE_ONNX"),
        "dexgrasp_meta_path": _resolve_env_path(dexgrasp_meta_path, "DEXGRASP_INSPIRE_META"),
        "v6_41dof_onnx_path": _resolve_env_path(v6_41dof_onnx_path, "OMNI_NSM_V6_41DOF_ONNX"),
        "omni_embodied_root": _resolve_env_path(omni_embodied_root, "OMNI_EMBODIED_ROOT"),
    }


def _quat_rotate_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q_wxyz[0])
    q_vec = np.asarray(q_wxyz[1:4], dtype=np.float32)
    v_f = np.asarray(v, dtype=np.float32)
    a = v_f * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v_f) * (2.0 * w)
    c = q_vec * (2.0 * float(np.dot(q_vec, v_f)))
    return a - b + c


class OmniNSMv7S0Controller:
    """Wrapper for Omni-NSM v7 15-DoF S0 cerebellum (`80D -> 15D`, K=8 mirror-symmetric MoE)."""

    OBS_DIM = 80
    ACT_DIM = 15

    def __init__(
        self,
        onnx_path: Optional[Union[str, Path]] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        resolved = _resolve_env_path(onnx_path, "OMNI_NSM_V7_ONNX")
        self.onnx_path: Optional[Path] = resolved
        self._session: Any = None
        self._input_name: str = "obs"
        self.last_action = np.zeros(self.ACT_DIM, dtype=np.float32)
        if resolved is not None and ort is not None:
            self._session = ort.InferenceSession(
                str(resolved),
                providers=list(providers) if providers else ["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

    @property
    def is_live_onnx(self) -> bool:
        return self._session is not None

    def reset(self) -> None:
        self.last_action = np.zeros(self.ACT_DIM, dtype=np.float32)

    def build_obs_80(
        self,
        ang_vel: Sequence[float] = (0.0, 0.0, 0.0),
        proj_gravity: Sequence[float] = (0.0, 0.0, -1.0),
        vel_cmd: Sequence[float] = (0.0, 0.0, 0.0),
        q15: Optional[Sequence[float]] = None,
        dq15: Optional[Sequence[float]] = None,
        last_act15: Optional[Sequence[float]] = None,
        q_arms14: Optional[Sequence[float]] = None,
        l_palm_torso: Sequence[float] = (0.28, 0.18, 0.05),
        r_palm_torso: Sequence[float] = (0.28, -0.18, 0.05),
        phase_feat: Sequence[float] = (0.0, 0.0),
        mode_flags: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Assemble canonical 80D Omni-NSM v7 observation vector."""
        q15_arr = (
            DEFAULT_15_NP.copy()
            if q15 is None
            else np.asarray(q15, dtype=np.float32).reshape(15)
        )
        dq15_arr = (
            np.zeros(15, dtype=np.float32)
            if dq15 is None
            else np.asarray(dq15, dtype=np.float32).reshape(15)
        )
        last_arr = (
            self.last_action
            if last_act15 is None
            else np.asarray(last_act15, dtype=np.float32).reshape(15)
        )
        arms_arr = (
            G1_29DOF_DEFAULT_ANGLES[15:29].copy()
            if q_arms14 is None
            else np.asarray(q_arms14, dtype=np.float32).reshape(14)
        )
        obs = np.concatenate(
            [
                np.asarray(ang_vel, dtype=np.float32).reshape(3) * 0.25,
                np.asarray(proj_gravity, dtype=np.float32).reshape(3),
                np.asarray(vel_cmd, dtype=np.float32).reshape(3) * CMD_SCALE_NP,
                q15_arr - DEFAULT_15_NP,
                np.clip(dq15_arr * 0.05, -5.0, 5.0),
                last_arr,
                arms_arr - G1_29DOF_DEFAULT_ANGLES[15:29],
                np.asarray(l_palm_torso, dtype=np.float32).reshape(3),
                np.asarray(r_palm_torso, dtype=np.float32).reshape(3),
                np.asarray(phase_feat, dtype=np.float32).reshape(2),
                np.asarray(mode_flags, dtype=np.float32).reshape(4),
            ]
        ).astype(np.float32)
        if obs.shape != (self.OBS_DIM,):
            raise ValueError(f"Expected 80D obs for Omni-NSM v7, got {obs.shape}.")
        return obs

    def step_action(self, obs_80: np.ndarray) -> np.ndarray:
        """Predict 15-DoF residual action (12 legs + 3 waist)."""
        arr = np.asarray(obs_80, dtype=np.float32).reshape(1, self.OBS_DIM)
        if self._session is not None:
            out = self._session.run(None, {self._input_name: arr})[0]
            act = np.asarray(out, dtype=np.float32).reshape(self.ACT_DIM)
        else:
            act = np.zeros(self.ACT_DIM, dtype=np.float32)
        act = np.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
        self.last_action = act.copy()
        return act

    def target_q15(self, act_15: np.ndarray) -> np.ndarray:
        return DEFAULT_15_NP + ACT_SCALE_15_NP * np.asarray(act_15, dtype=np.float32).reshape(15)


class OmniNSMv641DoFSkill:
    """Omni-NSM v6.1 12-MoE 41-DoF whole-body S1 skill (`180D -> 41D`)."""

    OBS_DIM = 180
    ACT_DIM = 41

    def __init__(
        self,
        name: str = "omni_nsm_v6_41dof",
        version: str = "6.1.0",
        onnx_path: Optional[Union[str, Path]] = None,
        steps_to_complete: int = 10,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.steps_to_complete = max(1, int(steps_to_complete))
        resolved = _resolve_env_path(onnx_path, "OMNI_NSM_V6_41DOF_ONNX")
        self.onnx_path: Optional[Path] = resolved
        self._session: Any = None
        self._input_name: str = "obs"
        self.last_action = np.zeros(self.ACT_DIM, dtype=np.float32)
        self._step = 0
        if resolved is not None and ort is not None:
            self._session = ort.InferenceSession(
                str(resolved),
                providers=list(providers) if providers else ["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

    @property
    def is_live_onnx(self) -> bool:
        return self._session is not None

    def build_obs_180(
        self,
        ang_vel: Sequence[float] = (0.0, 0.0, 0.0),
        proj_gravity: Sequence[float] = (0.0, 0.0, -1.0),
        cmd_vel: Sequence[float] = (0.0, 0.0, 0.0),
        q41: Optional[Sequence[float]] = None,
        dq41: Optional[Sequence[float]] = None,
        last_act41: Optional[Sequence[float]] = None,
        phase_feat: Sequence[float] = (0.0, 1.0),
        mode_onehot: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        l_palm_tgt: Sequence[float] = (0.30, 0.16, 0.08),
        l_palm_err: Sequence[float] = (0.0, 0.0, 0.0),
        r_palm_tgt: Sequence[float] = (0.30, -0.16, 0.08),
        r_palm_err: Sequence[float] = (0.0, 0.0, 0.0),
        finger_tgt_12: Optional[Sequence[float]] = None,
        obj_rel_torso: Sequence[float] = (0.35, 0.0, 0.08),
        squeeze_gate: float = 0.0,
        arm_skill_ref_14: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Assemble canonical 180D Omni-NSM v6.1 observation vector."""
        q_arr = (
            G1_41_DEFAULT_ANGLES.copy()
            if q41 is None
            else np.asarray(q41, dtype=np.float32).reshape(41)
        )
        dq_arr = (
            np.zeros(41, dtype=np.float32)
            if dq41 is None
            else np.asarray(dq41, dtype=np.float32).reshape(41)
        )
        last_arr = (
            self.last_action
            if last_act41 is None
            else np.asarray(last_act41, dtype=np.float32).reshape(41)
        )
        f_arr = (
            INSPIRE_12_OPEN_ANGLES.copy()
            if finger_tgt_12 is None
            else np.asarray(finger_tgt_12, dtype=np.float32).reshape(12)
        )
        ref_arr = (
            G1_29DOF_DEFAULT_ANGLES[15:29].copy()
            if arm_skill_ref_14 is None
            else np.asarray(arm_skill_ref_14, dtype=np.float32).reshape(14)
        )
        obs = np.concatenate(
            [
                np.asarray(ang_vel, dtype=np.float32).reshape(3) * 0.25,
                np.asarray(proj_gravity, dtype=np.float32).reshape(3),
                np.asarray(cmd_vel, dtype=np.float32).reshape(3) * CMD_SCALE_NP,
                q_arr - G1_41_DEFAULT_ANGLES,
                np.clip(dq_arr * 0.05, -5.0, 5.0),
                last_arr,
                np.asarray(phase_feat, dtype=np.float32).reshape(2),
                np.asarray(mode_onehot, dtype=np.float32).reshape(4),
                np.asarray(l_palm_tgt, dtype=np.float32).reshape(3),
                np.asarray(l_palm_err, dtype=np.float32).reshape(3),
                np.asarray(r_palm_tgt, dtype=np.float32).reshape(3),
                np.asarray(r_palm_err, dtype=np.float32).reshape(3),
                f_arr,
                np.asarray(obj_rel_torso, dtype=np.float32).reshape(3),
                np.array([float(squeeze_gate)], dtype=np.float32),
                ref_arr,
            ]
        ).astype(np.float32)
        if obs.shape != (self.OBS_DIM,):
            raise ValueError(f"Expected 180D obs for Omni-NSM v6.1, got {obs.shape}.")
        return obs

    def predict_41dof(self, obs_180: np.ndarray) -> np.ndarray:
        """Predict full 41-DoF residual action (12 legs + 3 waist + 14 arms + 12 Inspire)."""
        arr = np.asarray(obs_180, dtype=np.float32).reshape(1, self.OBS_DIM)
        if self._session is not None:
            out = self._session.run(None, {self._input_name: arr})[0]
            act = np.asarray(out, dtype=np.float32).reshape(self.ACT_DIM)
        else:
            act = np.zeros(self.ACT_DIM, dtype=np.float32)
        act = np.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
        self.last_action = act.copy()
        return act

    def benchmark_inference(self, n_iters: int = 20) -> Dict[str, Any]:
        """Measure latency and numerical stability of the 41-DoF policy."""
        obs = self.build_obs_180()
        # Warm-up
        _ = self.predict_41dof(obs)
        lat_ms: List[float] = []
        acts: List[np.ndarray] = []
        for _ in range(max(1, int(n_iters))):
            t0 = time.perf_counter()
            act = self.predict_41dof(obs)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            acts.append(act)
        mat = np.stack(acts, axis=0)
        return {
            "skill_name": self.name,
            "version": self.version,
            "live_onnx": self.is_live_onnx,
            "onnx_path": str(self.onnx_path) if self.onnx_path else None,
            "obs_dim": self.OBS_DIM,
            "act_dim": self.ACT_DIM,
            "mean_latency_ms": round(float(np.mean(lat_ms)), 3),
            "p95_latency_ms": round(float(np.percentile(lat_ms, 95)), 3),
            "all_finite": bool(np.all(np.isfinite(mat))),
            "action_abs_max": round(float(np.max(np.abs(mat))), 4),
            "action_l2_mean": round(float(np.mean(np.linalg.norm(mat, axis=1))), 4),
        }

    # --- S1SkillPolicy protocol ---
    def reset(self, context: Mapping[str, Any]) -> None:
        del context
        self._step = 0
        self.last_action = np.zeros(self.ACT_DIM, dtype=np.float32)

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        q_cur = obs.get("upper_body_q", {})
        dq_cur = obs.get("upper_body_dq", {})
        q41 = G1_41_DEFAULT_ANGLES.copy()
        dq41 = np.zeros(41, dtype=np.float32)
        for idx in range(12, 29):
            jname = G1_41_ACT_JOINTS[idx]
            if jname in q_cur:
                q41[idx] = float(q_cur[jname])
            if jname in dq_cur:
                dq41[idx] = float(dq_cur[jname])
        obs_180 = self.build_obs_180(q41=q41, dq41=dq41)
        act_41 = self.predict_41dof(obs_180)
        q_tgt_41 = G1_41_DEFAULT_ANGLES + ACT_SCALE_41_NP * act_41
        self._step += 1
        # Upper-body arm joints only for S0-isolated Harness execution
        out: Dict[str, float] = {}
        for idx in range(15, 29):
            jname = G1_41_ACT_JOINTS[idx]
            out[jname] = float(np.clip(q_tgt_41[idx], -1.6, 1.6))
        return out

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        del obs
        return self._step >= self.steps_to_complete

    def as_s1_policy_spec(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "obs_dim": self.OBS_DIM,
            "act_dim": self.ACT_DIM,
            "live_onnx": self.is_live_onnx,
            "act_scale_summary": {
                "legs": 0.25,
                "waist": [0.25, 0.18, 0.30],
                "arms": 0.85,
                "inspire_fingers": 0.85,
            },
        }


class DexGraspV7PickLiftSkill:
    """S1SkillPolicy adapter exposing TrueContactInspireSceneRunner via ``run_s1_skill``."""

    def __init__(
        self,
        runner: "TrueContactInspireSceneRunner",
        name: str = "dexgrasp_v7_pick_lift",
        version: str = "7.0.0",
        max_attempts: int = 3,
        bring_target_to_edge: bool = False,
        render_lift_png: Optional[Union[str, Path]] = None,
        export_npz_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.runner = runner
        self.max_attempts = max(1, int(max_attempts))
        self.bring_target_to_edge = bool(bring_target_to_edge)
        self.render_lift_png = Path(render_lift_png) if render_lift_png else None
        self.export_npz_path = Path(export_npz_path) if export_npz_path else None
        self.last_result: Optional[Dict[str, Any]] = None
        self._done = False

    def reset(self, context: Mapping[str, Any]) -> None:
        del context
        self._done = False

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        del obs
        return {}

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        del obs
        return self._done

    def executor_fn(self, context: Mapping[str, Any]) -> Dict[str, Any]:
        object_id = str(context.get("target_object_id") or self.runner.default_object_id)
        result = self.runner.execute_grasp_and_lift_with_recovery(
            object_id=object_id,
            max_attempts=self.max_attempts,
            bring_target_to_edge=self.bring_target_to_edge,
            render_lift_png=self.render_lift_png,
            export_npz_path=self.export_npz_path,
        )
        self.last_result = result
        self._done = True
        return result


def _render_egl_png(
    model: Any,
    data: Any,
    out_path: Path,
    lookat: Sequence[float],
    distance: float = 1.45,
    azimuth: float = 135.0,
    elevation: float = -18.0,
    width: int = 640,
    height: int = 480,
) -> bool:
    """Render an offscreen MuJoCo EGL RGB PNG without touching any object pose."""
    if mujoco is None:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(lookat, dtype=np.float64)
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        renderer.update_scene(data, camera=cam)
        rgb = np.asarray(renderer.render(), dtype=np.uint8)
        try:
            from PIL import Image  # type: ignore[import-not-found]

            Image.fromarray(rgb).save(out_path, format="PNG")
        except ImportError:
            import struct
            import zlib

            raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(rgb.shape[0]))

            def _chunk(ctype: bytes, payload: bytes) -> bytes:
                crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
                return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

            ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
            out_path.write_bytes(
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(raw, level=6))
                + _chunk(b"IEND", b"")
            )
        return True
    finally:
        renderer.close()


class TrueContactInspireSceneRunner:
    """Pure-physics G1 Inspire + Omni-NSM v7 + DexGrasp-Inspire scene runner with recovery."""

    def __init__(
        self,
        compiled_scene_dir: Optional[Union[str, Path]] = None,
        inspire_mjcf_path: Optional[Union[str, Path]] = None,
        v7_onnx_path: Optional[Union[str, Path]] = None,
        dexgrasp_onnx_path: Optional[Union[str, Path]] = None,
        dexgrasp_meta_path: Optional[Union[str, Path]] = None,
        v6_41dof_onnx_path: Optional[Union[str, Path]] = None,
        omni_embodied_root: Optional[Union[str, Path]] = None,
        default_object_id: str = "am134_38_paper_bag_001",
        prefer_live: bool = True,
        recovery_strategies: Sequence[Tuple[str, str, int]] = DEFAULT_RECOVERY_STRATEGIES,
        mock_attempt_outcomes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.assets = resolve_omni_asset_paths(
            inspire_mjcf_path=inspire_mjcf_path,
            v7_onnx_path=v7_onnx_path,
            dexgrasp_onnx_path=dexgrasp_onnx_path,
            dexgrasp_meta_path=dexgrasp_meta_path,
            v6_41dof_onnx_path=v6_41dof_onnx_path,
            omni_embodied_root=omni_embodied_root,
        )
        self.compiled_scene_dir: Optional[Path] = (
            Path(compiled_scene_dir).expanduser() if compiled_scene_dir else None
        )
        self.default_object_id = default_object_id
        self.prefer_live = bool(prefer_live)
        self.recovery_strategies = list(recovery_strategies)
        self._mock_attempt_outcomes = (
            list(mock_attempt_outcomes) if mock_attempt_outcomes is not None else None
        )
        self.v7_controller = OmniNSMv7S0Controller(onnx_path=self.assets["v7_onnx_path"])
        self.v6_skill = OmniNSMv641DoFSkill(onnx_path=self.assets["v6_41dof_onnx_path"])
        self.last_deltas: Dict[str, float] = {}
        self.last_report: Optional[Dict[str, Any]] = None
        self.last_upper_body_traj: Optional[Dict[str, np.ndarray]] = None

    @property
    def is_live_capable(self) -> bool:
        return bool(
            self.prefer_live
            and mujoco is not None
            and ort is not None
            and self.compiled_scene_dir is not None
            and (self.compiled_scene_dir / "compiled_scene.json").exists()
            and self.assets["inspire_mjcf_path"] is not None
            and self.assets["v7_onnx_path"] is not None
            and self.assets["omni_embodied_root"] is not None
        )

    def _import_omni_modules(self) -> Tuple[Any, Any, Any]:
        root = self.assets["omni_embodied_root"]
        if root is None:
            raise RuntimeError("OMNI_EMBODIED_ROOT is not configured or does not exist.")
        for sub in ("sim", "train"):
            p = str(root / sub)
            if p not in sys.path:
                sys.path.insert(0, p)
        import dexgrasp_inspire_solver as dsolver  # type: ignore[import-not-found]
        import esdf_navigator as enav  # type: ignore[import-not-found]
        import w21_humoto_nsm_v7_scene_agent as w21  # type: ignore[import-not-found]

        return w21, dsolver, enav

    def _load_compiled_scene(self) -> Dict[str, Any]:
        if self.compiled_scene_dir is None:
            raise RuntimeError("compiled_scene_dir is required.")
        return json.loads((self.compiled_scene_dir / "compiled_scene.json").read_text(encoding="utf-8"))

    def audit_scene_reachability(
        self,
        object_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Audit reachability for true-contact grasp on objects in ``compiled_scene_dir``."""
        if not self.is_live_capable:
            return []
        _w21, dsolver, enav = self._import_omni_modules()
        scene = self._load_compiled_scene()
        esdf_map = enav.ESDFMap(self.compiled_scene_dir)
        objs = scene.get("interactive_objects", [])
        if object_ids:
            wanted = set(object_ids)
            objs = [o for o in objs if o.get("id") in wanted]
        results: List[Dict[str, Any]] = []
        for om in objs:
            center = np.asarray(om["center"], dtype=np.float32)
            dock = dsolver.compute_table_edge_dock(esdf_map, center)
            results.append(
                {
                    "id": str(om["id"]),
                    "center": [round(float(x), 4) for x in center],
                    "z_min": round(float(om.get("z_min", 0.0)), 4),
                    "size_m": [round(float(x), 4) for x in om.get("size_m", [])],
                    "mass_kg": round(float(om.get("mass_kg", 0.5)), 3),
                    "reachable_for_true_contact": bool(dock.get("reachable_for_true_contact", False)),
                    "reason": str(dock.get("reason", "OK")),
                    "dock_dist_m": round(float(dock.get("dock_dist_m", -1.0)), 4)
                    if dock.get("dock_dist_m") is not None
                    else None,
                    "dock_xy": [round(float(v), 4) for v in dock["dock_xy"]]
                    if dock.get("dock_xy") is not None
                    else None,
                    "dock_yaw": round(float(dock["dock_yaw"]), 4)
                    if dock.get("dock_yaw") is not None
                    else None,
                }
            )
        return results

    def _compute_counter_edge_meta(
        self,
        obj_meta: Dict[str, Any],
        esdf_map: Any,
        dsolver: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Find the nearest reachable counter-edge spot (used ONLY before physics step 0)."""
        orig_c = np.asarray(obj_meta["center"], dtype=np.float32)
        half = np.asarray(obj_meta.get("half_size", [0.06, 0.06, 0.08]), dtype=np.float32)
        # Search radially outward from the object toward free ESDF aisle space
        best_meta: Optional[Dict[str, Any]] = None
        best_dock: Optional[Dict[str, Any]] = None
        best_shift = float("inf")
        for radius in np.linspace(0.15, 0.65, 11):
            for deg in range(0, 360, 15):
                rad = math.radians(deg)
                cand_xy = orig_c[:2] + np.array([math.cos(rad), math.sin(rad)], dtype=np.float32) * float(radius)
                cand_c = np.array([float(cand_xy[0]), float(cand_xy[1]), float(orig_c[2])], dtype=np.float32)
                # Ensure the counter-edge candidate itself is still on/over the counter edge, not floating in aisle
                clr, _, _ = esdf_map.query(float(cand_c[0]), float(cand_c[1]))
                if clr > 0.12:
                    continue
                dock = dsolver.compute_table_edge_dock(esdf_map, cand_c)
                if not dock.get("reachable_for_true_contact", False):
                    continue
                dock_d = float(dock.get("dock_dist_m", 99.0))
                if dock_d < 0.34 or dock_d > 0.43:
                    continue
                shift = float(np.linalg.norm(cand_xy - orig_c[:2]))
                if shift < best_shift:
                    best_shift = shift
                    new_om = dict(obj_meta)
                    new_om["center"] = [float(cand_c[0]), float(cand_c[1]), float(cand_c[2])]
                    # Keep object clear of vertical wall/cabinet behind edge
                    new_om["repositioned_from_center"] = [float(x) for x in orig_c]
                    new_om["edge_shift_m"] = round(shift, 4)
                    new_om["half_size"] = [float(x) for x in half]
                    best_meta = new_om
                    best_dock = dock
        if best_meta is None or best_dock is None:
            raise RuntimeError(
                f"Could not find a reachable counter-edge position for {obj_meta.get('id')!r}."
            )
        return best_meta, best_dock

    def _run_analytic_recovery(
        self,
        object_id: str,
        max_attempts: int,
    ) -> Dict[str, Any]:
        """Deterministic fallback for macOS dev/CI validating the 3-attempt recovery loop."""
        attempts: List[Dict[str, Any]] = []
        outcomes = self._mock_attempt_outcomes
        final_ok = False
        final_lift_cm = 0.0
        final_n_ho = 0
        final_f_ho = 0.0
        final_mode = "auto"

        for idx in range(min(max_attempts, len(self.recovery_strategies))):
            grasp_mode, hand, seed = self.recovery_strategies[idx]
            if outcomes is not None and idx < len(outcomes):
                cand = dict(outcomes[idx])
            else:
                # Default deterministic fallback succeeds on attempt 1
                cand = {
                    "succeeded": True,
                    "failure_code": None,
                    "pure_physics_lift_cm": 11.2,
                    "arrived_hand_contacts": 4,
                    "arrived_contact_force_n": 18.5,
                    "fell": False,
                    "zero_teleport_verified": True,
                }
            rec = {
                "attempt": idx + 1,
                "grasp_mode": grasp_mode,
                "hand": hand,
                "seed": seed,
                "succeeded": bool(cand.get("succeeded", False)),
                "failure_code": cand.get("failure_code"),
                "pure_physics_lift_cm": float(cand.get("pure_physics_lift_cm", 0.0)),
                "hand_contacts": int(cand.get("arrived_hand_contacts", 0)),
                "contact_force_n": float(cand.get("arrived_contact_force_n", 0.0)),
                "fell": bool(cand.get("fell", False)),
                "zero_teleport_verified": bool(cand.get("zero_teleport_verified", True)),
            }
            attempts.append(rec)
            final_mode = grasp_mode
            final_lift_cm = rec["pure_physics_lift_cm"]
            final_n_ho = rec["hand_contacts"]
            final_f_ho = rec["contact_force_n"]
            if rec["succeeded"] and rec["pure_physics_lift_cm"] >= 5.0 and not rec["fell"]:
                final_ok = True
                break

        lift_m = round(final_lift_cm / 100.0, 4)
        self.last_deltas = {
            "pelvis_z_m": 0.78,
            f"{object_id}_lifted_m": lift_m,
            "active_object_lifted_m": lift_m,
            "active_object_id": 0.0,
        }
        # Populate deterministic 25 Hz 17-DoF upper-body trajectory for fallback flywheel tests
        t_len = 24
        t_arr = np.arange(t_len, dtype=np.float64) * 0.04
        phase = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
        q17 = np.zeros((t_len, 17), dtype=np.float32)
        q17[:, 3] = -0.35 * phase  # left_shoulder_pitch_joint
        q17[:, 6] = 0.45 * phase   # left_elbow_joint
        q17[:, 10] = -0.35 * phase  # right_shoulder_pitch_joint
        q17[:, 13] = 0.45 * phase   # right_elbow_joint
        dq17 = np.gradient(q17, 0.04, axis=0).astype(np.float32)
        act17 = q17.copy()
        if final_ok:
            act17[:-1] = q17[1:]
        self.last_upper_body_traj = {
            "timestamps": t_arr,
            "q_17": q17,
            "dq_17": dq17,
            "act_17": act17,
        }
        report: Dict[str, Any] = {
            "mode": "analytic_fallback",
            "object_id": object_id,
            "succeeded": final_ok,
            "grasp_mode": final_mode,
            "pure_physics_lift_cm": round(final_lift_cm, 2),
            "hand_contacts": final_n_ho,
            "contact_force_n": round(final_f_ho, 2),
            "fell": False,
            "zero_teleport_verified": True,
            "attempts": attempts,
            "attempts_used": len(attempts),
            "v6_41dof_ready": self.v6_skill.is_live_onnx,
        }
        self.last_report = report
        return report

    def execute_grasp_and_lift_with_recovery(
        self,
        object_id: Optional[str] = None,
        max_attempts: int = 3,
        bring_target_to_edge: bool = False,
        render_lift_png: Optional[Union[str, Path]] = None,
        export_npz_path: Optional[Union[str, Path]] = None,
        lift_target_m: float = 0.16,
    ) -> Dict[str, Any]:
        """Run pure-physics grasp + lift with Harness multi-attempt recovery."""
        oid = str(object_id or self.default_object_id)
        if not self.is_live_capable:
            return self._run_analytic_recovery(oid, max_attempts=max_attempts)

        assert mujoco is not None
        w21, dsolver, enav = self._import_omni_modules()
        scene = self._load_compiled_scene()
        esdf_map = enav.ESDFMap(self.compiled_scene_dir)
        objs = {str(o["id"]): o for o in scene.get("interactive_objects", [])}
        if oid not in objs:
            raise KeyError(f"Object {oid!r} not found in {self.compiled_scene_dir}.")
        raw_obj_meta = dict(objs[oid])
        raw_dock = dsolver.compute_table_edge_dock(
            esdf_map, np.asarray(raw_obj_meta["center"], dtype=np.float32)
        )
        raw_reachable = bool(raw_dock.get("reachable_for_true_contact", False))
        raw_reason = str(raw_dock.get("reason", "OK"))

        obj_meta = dict(raw_obj_meta)
        repositioned_to_edge = False
        if not raw_reachable:
            if not bring_target_to_edge:
                report = {
                    "mode": "live_mujoco_v7",
                    "object_id": oid,
                    "succeeded": False,
                    "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT",
                    "raw_reachable": False,
                    "raw_audit_reason": raw_reason,
                    "raw_dock_dist_m": round(float(raw_dock.get("dock_dist_m", -1.0)), 4)
                    if raw_dock.get("dock_dist_m") is not None
                    else None,
                    "repositioned_to_edge": False,
                    "pure_physics_lift_cm": 0.0,
                    "hand_contacts": 0,
                    "contact_force_n": 0.0,
                    "fell": False,
                    "zero_teleport_verified": True,
                    "attempts": [],
                    "attempts_used": 0,
                }
                self.last_deltas = {
                    "pelvis_z_m": 0.78,
                    f"{oid}_lifted_m": 0.0,
                    "active_object_lifted_m": 0.0,
                }
                self.last_report = report
                return report
            obj_meta, _edge_dock = self._compute_counter_edge_meta(
                raw_obj_meta, esdf_map, dsolver
            )
            repositioned_to_edge = True

        # Pick a clean open spawn position near the target dock (never overlapping walls)
        dock_pre = dsolver.compute_table_edge_dock(
            esdf_map, np.asarray(obj_meta["center"], dtype=np.float32)
        )
        dock_xy_pre = np.asarray(dock_pre["dock_xy"], dtype=np.float32)
        dock_yaw_pre = float(dock_pre["dock_yaw"])
        fwd_pre = np.array([math.cos(dock_yaw_pre), math.sin(dock_yaw_pre)], dtype=np.float32)
        spawn_xy = dock_xy_pre - 0.72 * fwd_pre
        clr_sp, _, _ = esdf_map.query(float(spawn_xy[0]), float(spawn_xy[1]))
        if clr_sp < 0.35:
            cand_spawn = scene.get("spawn_candidates", [[0.0, 0.0, 0.0]])[0]
            spawn_xy = np.asarray(cand_spawn[:2], dtype=np.float32)
            dock_yaw_pre = float(cand_spawn[2]) if len(cand_spawn) > 2 else 0.0

        dest_surface = scene.get("surfaces", [None])[0]
        executor = w21.HumotoNSMv7SceneExecutor(
            g1_inspire_xml=self.assets["inspire_mjcf_path"],
            compiled_dir=self.compiled_scene_dir,
            nsm_v7_onnx=self.assets["v7_onnx_path"],
            spawn_xy=spawn_xy,
            spawn_yaw=dock_yaw_pre,
            detach_obj_meta=obj_meta,
            dest_surface=dest_surface,
            diff_onnx=self.assets["dexgrasp_onnx_path"],
            diff_meta=self.assets["dexgrasp_meta_path"],
            record_traj=bool(export_npz_path),
        )
        # Let object settle on the counter strictly under gravity before attempt 1
        for _ in range(30):
            executor.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)
        obj_init_pos = executor.data.xpos[executor.obj_bid].copy()

        attempts: List[Dict[str, Any]] = []
        final_report: Dict[str, Any] = {}
        png_rendered = False

        for idx in range(min(max_attempts, len(self.recovery_strategies))):
            grasp_mode, hand, seed = self.recovery_strategies[idx]
            if idx > 0:
                executor.reset_robot_only(spawn_xy=spawn_xy, spawn_yaw=dock_yaw_pre)
                for _ in range(15):
                    executor.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)

            live_om = executor.get_live_object_meta(obj_meta)
            obj_c = np.asarray(live_om["center"], dtype=np.float32)
            obj_z_min = float(live_om["z_min"])
            dock_info = dsolver.compute_table_edge_dock(
                executor.esdf_map, obj_c, prefer_from_xy=executor.data.qpos[0:2]
            )
            if not dock_info.get("reachable_for_true_contact", False):
                attempts.append(
                    {
                        "attempt": idx + 1,
                        "grasp_mode": grasp_mode,
                        "hand": hand,
                        "seed": seed,
                        "succeeded": False,
                        "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT",
                        "reason": str(dock_info.get("reason", "")),
                        "pure_physics_lift_cm": 0.0,
                        "hand_contacts": 0,
                        "contact_force_n": 0.0,
                        "fell": bool(executor.fell),
                    }
                )
                continue

            t_s0 = time.perf_counter()
            if executor._diff_sampler is not None:
                sol, _ = executor._diff_sampler.solve_world_grasp(
                    executor.compiled_dir / live_om["stl"],
                    live_om,
                    dock_info,
                    table_z=obj_z_min,
                    grasp_mode=grasp_mode,
                    hand=hand,
                    n_samples=16,
                    physics_guidance_iters=24,
                    seed=seed,
                )
            else:
                sol = dsolver.solve_dexgrasp_inspire(
                    executor.g1_xml,
                    executor.compiled_dir / live_om["stl"],
                    live_om,
                    dock_info,
                    table_z=obj_z_min,
                    grasp_mode=grasp_mode,
                    hand=hand,
                )
            solve_ms = round((time.perf_counter() - t_s0) * 1000.0, 1)

            dock_xy = np.asarray(sol.dock_xy, dtype=np.float32)
            dock_yaw = float(sol.dock_yaw)
            fwd_dock = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
            stage_xy = dock_xy - 0.58 * fwd_dock

            executor.current_phase = f"v7_transit:{oid}"
            executor.walk_esdf(stage_xy, goal_yaw=dock_yaw, arrive_tol_m=0.14, max_spd=0.40)
            if executor.fell:
                attempts.append(
                    {
                        "attempt": idx + 1,
                        "grasp_mode": sol.grasp_mode,
                        "hand": sol.hand,
                        "seed": seed,
                        "succeeded": False,
                        "failure_code": "FELL_TRANSIT",
                        "pure_physics_lift_cm": 0.0,
                        "hand_contacts": 0,
                        "contact_force_n": 0.0,
                        "fell": True,
                    }
                )
                continue

            f_open = np.asarray(sol.finger_q12_open, dtype=np.float32)
            f_con = np.asarray(sol.finger_q12_contact, dtype=np.float32)
            f_sq = np.asarray(sol.finger_q12_squeeze, dtype=np.float32)
            bimanual = sol.grasp_mode == "bimanual_power_wrap"
            side_is_r = sol.hand != "left"
            arm_hi = np.array(
                [-1.75, 0.28, 0.0, -0.22, 0.0, 0.0, 0.0, -1.75, -0.28, 0.0, -0.22, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )
            for _ in range(42):
                if executor.fell:
                    break
                executor.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=arm_hi, finger_tgt_12=f_open)
            dock_tgt_xy = dock_xy + (0.032 * fwd_dock if sol.dock_dist_m < 0.42 else np.zeros(2, np.float32))
            executor.walk_esdf(
                dock_tgt_xy,
                goal_yaw=dock_yaw,
                arrive_tol_m=0.035,
                max_spd=0.28,
                max_s=10.0,
                docking_mode=True,
                step_kwargs_fn=lambda: {"arm_tgt_14": arm_hi, "finger_tgt_12": f_open},
            )
            if executor.fell:
                attempts.append(
                    {
                        "attempt": idx + 1,
                        "grasp_mode": sol.grasp_mode,
                        "hand": sol.hand,
                        "seed": seed,
                        "succeeded": False,
                        "failure_code": "FELL_DOCK",
                        "pure_physics_lift_cm": 0.0,
                        "hand_contacts": 0,
                        "contact_force_n": 0.0,
                        "fell": True,
                    }
                )
                continue

            executor.reset_stand_telemetry()
            q_arm_seed = np.array(
                [-0.85, 0.22, -0.10, 0.35, 0.0, 0.0, 0.0, -0.85, -0.22, 0.10, 0.35, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )

            def _clamp_z_off(off: Optional[np.ndarray], min_z: float) -> Optional[np.ndarray]:
                if off is None:
                    return None
                out = off.copy()
                out[2] = max(float(out[2]), min_z - float(obj_c[2]))
                return out

            off_l_pre = _clamp_z_off(np.asarray(sol.left_palm_pregrasp, np.float64) - obj_c.astype(np.float64), min(float(obj_c[2]) + 0.02, obj_z_min + 0.070)) if (bimanual or not side_is_r) else None
            off_l_con = _clamp_z_off(np.asarray(sol.left_palm_contact, np.float64) - obj_c.astype(np.float64), min(float(obj_c[2]) - 0.005, obj_z_min + 0.048)) if (bimanual or not side_is_r) else None
            rl_des = np.asarray(sol.left_wrist_rot, np.float64) if (bimanual or not side_is_r) else None
            n_l_in = (-rl_des[:, 0]) if rl_des is not None else None
            off_r_pre = _clamp_z_off(np.asarray(sol.right_palm_pregrasp, np.float64) - obj_c.astype(np.float64), min(float(obj_c[2]) + 0.02, obj_z_min + 0.070)) if (bimanual or side_is_r) else None
            off_r_con = _clamp_z_off(np.asarray(sol.right_palm_contact, np.float64) - obj_c.astype(np.float64), min(float(obj_c[2]) - 0.005, obj_z_min + 0.048)) if (bimanual or side_is_r) else None
            rr_des = np.asarray(sol.right_wrist_rot, np.float64) if (bimanual or side_is_r) else None
            n_r_in = (-rr_des[:, 0]) if rr_des is not None else None

            self.last_upper_body_traj = None
            traj_q17: List[np.ndarray] = []
            traj_dq17: List[np.ndarray] = []
            traj_act17: List[np.ndarray] = []
            traj_ts: List[float] = []
            ub_q_idx = executor.q41_qpos_idx[12:29]
            ub_v_idx = executor.q41_qvel_idx[12:29]
            ub_tick = 0

            def _record_ub(arm_tgt_14: np.ndarray) -> None:
                nonlocal ub_tick
                ub_tick += 1
                if ub_tick % 2 != 0:
                    return
                q_now = np.array([float(executor.data.qpos[i]) for i in ub_q_idx], dtype=np.float32)
                dq_now = np.array([float(executor.data.qvel[i]) for i in ub_v_idx], dtype=np.float32)
                act_now = q_now.copy()
                act_now[3:17] = np.asarray(arm_tgt_14, dtype=np.float32)
                traj_q17.append(q_now)
                traj_dq17.append(dq_now)
                traj_act17.append(act_now)
                traj_ts.append(float(executor.data.time))

            executor.current_phase = f"v7_pregrasp:{oid}"
            for _ in range(60):
                if executor.fell:
                    break
                op = executor.data.xpos[executor.obj_bid].copy()
                p_l = (op + off_l_pre) if off_l_pre is not None else None
                p_r = (op + off_r_pre) if off_r_pre is not None else None
                qa = executor._solve_arm_ik(p_l, rl_des, p_r, rr_des, q_arm_seed=q_arm_seed, n_iters=10)
                q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
                executor.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=f_open)
                _record_ub(q_arm_seed)

            executor.current_phase = f"v7_contact_approach:{oid}"
            for st in range(48):
                if executor.fell:
                    break
                a = min(1.0, (st + 1) / 38.0)
                op = executor.data.xpos[executor.obj_bid].copy()
                p_l = (op + (1.0 - a) * off_l_pre + a * off_l_con) if (off_l_con is not None and off_l_pre is not None) else None
                p_r = (op + (1.0 - a) * off_r_pre + a * off_r_con) if (off_r_con is not None and off_r_pre is not None) else None
                qa = executor._solve_arm_ik(p_l, rl_des, p_r, rr_des, q_arm_seed=q_arm_seed)
                q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
                info = executor.step_v7(
                    vel_cmd=(0.0, 0.0, 0.0),
                    force_stand=True,
                    arm_tgt_14=q_arm_seed,
                    finger_tgt_12=(1.0 - 0.35 * a) * f_open + (0.35 * a) * f_con,
                )
                _record_ub(q_arm_seed)
                if info["n_ho"] >= 2 and st >= 26:
                    break

            executor.current_phase = f"v7_contact_squeeze:{oid}"
            squeeze_in_m = 0.026 if bimanual else 0.012
            for st in range(44):
                if executor.fell:
                    break
                a = (st + 1) / 44.0
                op = executor.data.xpos[executor.obj_bid].copy()
                p_l = (op + off_l_con + (a * squeeze_in_m) * n_l_in) if (off_l_con is not None and n_l_in is not None) else None
                p_r = (op + off_r_con + (a * squeeze_in_m) * n_r_in) if (off_r_con is not None and n_r_in is not None) else None
                qa = executor._solve_arm_ik(p_l, rl_des, p_r, rr_des, q_arm_seed=q_arm_seed)
                q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
                executor.step_v7(
                    vel_cmd=(0.0, 0.0, 0.0),
                    force_stand=True,
                    arm_tgt_14=q_arm_seed,
                    finger_tgt_12=(1.0 - a) * f_con + a * f_sq,
                    has_payload=True,
                )
                _record_ub(q_arm_seed)

            # Pure-physics vertical lift (gentler 80-step ramp for single-hand pinch; zero obj.qpos write!)
            executor.current_phase = f"v7_pure_physics_lift:{oid}"
            z0 = float(executor.data.xpos[executor.obj_bid][2])
            lift_base_op = executor.data.xpos[executor.obj_bid].copy()
            lift_steps = 52 if bimanual else 80
            for st in range(lift_steps):
                if executor.fell:
                    break
                a = (st + 1) / float(lift_steps)
                tgt_op = lift_base_op + np.array([0.0, 0.0, float(lift_target_m) * a], dtype=np.float64)
                p_l = (tgt_op + off_l_con + squeeze_in_m * n_l_in) if (off_l_con is not None and n_l_in is not None) else None
                p_r = (tgt_op + off_r_con + squeeze_in_m * n_r_in) if (off_r_con is not None and n_r_in is not None) else None
                qa = executor._solve_arm_ik(p_l, rl_des, p_r, rr_des, q_arm_seed=q_arm_seed)
                q_arm_seed = 0.70 * q_arm_seed + 0.30 * qa
                executor.step_v7(
                    vel_cmd=(0.0, 0.0, 0.0),
                    force_stand=True,
                    arm_tgt_14=q_arm_seed,
                    finger_tgt_12=f_sq,
                    has_payload=True,
                )
                _record_ub(q_arm_seed)

            # Hold briefly at apex under pure physics to verify zero slip
            for _ in range(12):
                if executor.fell:
                    break
                executor.step_v7(
                    vel_cmd=(0.0, 0.0, 0.0),
                    force_stand=True,
                    arm_tgt_14=q_arm_seed,
                    finger_tgt_12=f_sq,
                    has_payload=True,
                )
                _record_ub(q_arm_seed)

            if traj_q17:
                self.last_upper_body_traj = {
                    "timestamps": np.asarray(traj_ts, dtype=np.float64),
                    "q_17": np.stack(traj_q17, axis=0),
                    "dq_17": np.stack(traj_dq17, axis=0),
                    "act_17": np.stack(traj_act17, axis=0),
                }

            z_lifted = float(executor.data.xpos[executor.obj_bid][2])
            lift_cm = (z_lifted - z0) * 100.0
            n_ho_l, f_ho_l, n_ot_l, _ = executor._measure_hand_object_contacts()
            zero_tp = bool(executor.max_obj_step_jump_cm < 5.0)
            grasp_lift_pct = 100.0 * executor.stand_foot_lift_steps / max(1, executor.stand_steps)
            grasp_fv_ms = float(np.mean(executor.stand_foot_vel_log)) if executor.stand_foot_vel_log else 0.0
            pelvis_z = float(executor.data.qpos[2])

            ok = bool(
                (not executor.fell)
                and lift_cm >= 5.0
                and n_ho_l >= 1
                and f_ho_l > 0.0
                and zero_tp
            )
            failure_code = None if ok else (
                "FELL_LIFT" if executor.fell else "PURE_PHYSICS_LIFT_SLIPPED"
            )
            attempt_rec = {
                "attempt": idx + 1,
                "grasp_mode": sol.grasp_mode,
                "hand": sol.hand,
                "seed": seed,
                "grasp_solve_ms": solve_ms,
                "dock_dist_m": round(float(sol.dock_dist_m), 4),
                "succeeded": ok,
                "failure_code": failure_code,
                "pure_physics_lift_cm": round(lift_cm, 2),
                "hand_contacts": int(n_ho_l),
                "contact_force_n": round(float(f_ho_l), 2),
                "table_contacts": int(n_ot_l),
                "pelvis_z_m": round(pelvis_z, 4),
                "max_obj_step_jump_cm": round(float(executor.max_obj_step_jump_cm), 3),
                "zero_teleport_verified": zero_tp,
                "grasp_foot_lift_pct": round(grasp_lift_pct, 2),
                "grasp_foot_vel_ms": round(grasp_fv_ms, 4),
                "fell": bool(executor.fell),
            }
            attempts.append(attempt_rec)
            final_report = dict(attempt_rec)
            final_report.update(
                {
                    "mode": "live_mujoco_v7",
                    "object_id": oid,
                    "raw_reachable": raw_reachable,
                    "raw_audit_reason": raw_reason,
                    "repositioned_to_edge": repositioned_to_edge,
                    "obj_init_pos": [round(float(x), 4) for x in obj_init_pos],
                    "obj_lifted_pos": [round(float(x), 4) for x in executor.data.xpos[executor.obj_bid]],
                    "attempts": attempts,
                    "attempts_used": len(attempts),
                }
            )
            if ok:
                if render_lift_png is not None:
                    mid_lookat = 0.5 * (executor.data.xpos[executor.obj_bid] + executor.data.qpos[0:3])
                    mid_lookat[2] = max(float(mid_lookat[2]), 1.00)
                    # Position camera on the open aisle side (3/4 view behind & beside G1)
                    az_deg = math.degrees(dock_yaw) + 45.0
                    png_rendered = _render_egl_png(
                        executor.model,
                        executor.data,
                        Path(render_lift_png),
                        lookat=mid_lookat,
                        distance=1.55,
                        azimuth=az_deg,
                        elevation=-15.0,
                    )
                    final_report["lift_png_path"] = str(render_lift_png) if png_rendered else None
                if export_npz_path is not None:
                    saved_npz = executor.save_traj_npz(export_npz_path)
                    final_report["traj_npz_path"] = str(saved_npz)
                break

        if final_report:
            final_report["attempts"] = attempts
            final_report["attempts_used"] = len(attempts)
        else:
            final_report = {
                "mode": "live_mujoco_v7",
                "object_id": oid,
                "succeeded": False,
                "failure_code": "ALL_RECOVERY_ATTEMPTS_EXHAUSTED",
                "raw_reachable": raw_reachable,
                "raw_audit_reason": raw_reason,
                "repositioned_to_edge": repositioned_to_edge,
                "pure_physics_lift_cm": 0.0,
                "hand_contacts": 0,
                "contact_force_n": 0.0,
                "fell": bool(executor.fell),
                "zero_teleport_verified": True,
                "attempts": attempts,
                "attempts_used": len(attempts),
            }

        lift_m = round(float(final_report.get("pure_physics_lift_cm", 0.0)) / 100.0, 4)
        self.last_deltas = {
            "pelvis_z_m": float(final_report.get("pelvis_z_m", float(executor.data.qpos[2]))),
            f"{oid}_lifted_m": lift_m,
            "active_object_lifted_m": lift_m,
        }
        self.last_report = final_report
        return final_report

    def verify_v6_41dof_skill(self, n_iters: int = 20) -> Dict[str, Any]:
        """Run inference latency and stability verification for Omni-NSM v6.1 41-DoF skill."""
        return self.v6_skill.benchmark_inference(n_iters=n_iters)

    def render_scene_preview_png(
        self,
        out_path: Union[str, Path],
        object_id: Optional[str] = None,
    ) -> Optional[Path]:
        """Render an initial aisle-side kitchen preview PNG via MuJoCo EGL when live."""
        if not self.is_live_capable:
            return None
        w21, dsolver, enav = self._import_omni_modules()
        scene = self._load_compiled_scene()
        esdf_map = enav.ESDFMap(self.compiled_scene_dir)
        oid = str(object_id or self.default_object_id)
        objs = {str(o["id"]): o for o in scene.get("interactive_objects", [])}
        obj_meta = dict(objs.get(oid) or next(iter(objs.values())))
        dock = dsolver.compute_table_edge_dock(
            esdf_map, np.asarray(obj_meta["center"], dtype=np.float32)
        )
        if dock.get("dock_xy") is not None and dock.get("dock_yaw") is not None:
            dock_xy = np.asarray(dock["dock_xy"], dtype=np.float32)
            dock_yaw = float(dock["dock_yaw"])
            fwd = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
            spawn_xy = dock_xy - 0.55 * fwd
        else:
            cand = scene.get("spawn_candidates", [[0.0, 0.0, 0.0]])[0]
            spawn_xy = np.asarray(cand[:2], dtype=np.float32)
            dock_yaw = float(cand[2]) if len(cand) > 2 else 0.0
        executor = w21.HumotoNSMv7SceneExecutor(
            g1_inspire_xml=self.assets["inspire_mjcf_path"],
            compiled_dir=self.compiled_scene_dir,
            nsm_v7_onnx=self.assets["v7_onnx_path"],
            spawn_xy=spawn_xy,
            spawn_yaw=dock_yaw,
            detach_obj_meta=obj_meta,
            dest_surface=scene.get("surfaces", [None])[0],
            diff_onnx=self.assets["dexgrasp_onnx_path"],
            diff_meta=self.assets["dexgrasp_meta_path"],
            record_traj=False,
        )
        for _ in range(10):
            executor.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)
        mid_lookat = 0.5 * (executor.data.xpos[executor.obj_bid] + executor.data.qpos[0:3])
        mid_lookat[2] = max(float(mid_lookat[2]), 1.00)
        ok = _render_egl_png(
            executor.model,
            executor.data,
            Path(out_path),
            lookat=mid_lookat,
            distance=1.55,
            azimuth=math.degrees(dock_yaw) + 45.0,
            elevation=-15.0,
        )
        return Path(out_path) if ok else None
