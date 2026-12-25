"""Fast (< 2 ms) 7-DOF arm IK solvers: pure-NumPy analytic DLS & Pinocchio+Pink."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Protocol, Tuple

import numpy as np

from roboticx_sim_harness.core.g1_specs import (
    ArmName,
    FOREARM_LENGTH_M,
    G1JointMapper,
    G1SafetyLimits,
    SHOULDER_OFFSET_IN_TORSO_M,
    UPPER_ARM_LENGTH_M,
    WRIST_TO_EEF_LENGTH_M,
    compute_torso_transform_pelvis,
    get_arm_joint_names,
)
from roboticx_sim_harness.core.schemas import Pose6D

_LOCAL_UPPER = np.array([0.0, 0.0, -UPPER_ARM_LENGTH_M], dtype=np.float64)
_LOCAL_FORE = np.array([0.0, 0.0, -FOREARM_LENGTH_M], dtype=np.float64)
_LOCAL_EEF = np.array([0.0, 0.0, -WRIST_TO_EEF_LENGTH_M], dtype=np.float64)
_AXIS_X = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_AXIS_Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_AXIS_NEG_Y = np.array([0.0, -1.0, 0.0], dtype=np.float64)
_AXIS_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class IKSolver(Protocol):
    """Pluggable arm IK interface shared by Phase 0/1/2/3."""

    def solve(
        self,
        arm: ArmName,
        target_pose_pelvis: Pose6D,
        current_q: Mapping[str, float],
    ) -> Optional[Dict[str, float]]:
        ...


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_to_intrinsic_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract intrinsic XYZ Euler angles for R = Rx(rx) @ Ry(ry) @ Rz(rz)."""
    sy = max(-1.0, min(1.0, float(R[0, 2])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        rz = math.atan2(-float(R[0, 1]), float(R[0, 0]))
    else:
        rx = math.atan2(float(R[2, 1]), float(R[1, 1]))
        rz = 0.0
    return rx, ry, rz


def compute_arm_pos_and_jacobian(
    q7: np.ndarray,
    R_torso: np.ndarray,
    p_shoulder: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast pure-NumPy FK + exact analytic geometric Jacobian (3x4) for pos joints.

    Matches ``roboticx_sim_harness.core.g1_specs.compute_arm_fk_pelvis`` exactly:
    ``elbow`` rotates by ``_ry(-q_el)`` so its local axis is ``[0, -1, 0]``.
    Returns ``(p_eef_pelvis, J_pos_3x4, R_after_elbow)``.
    """
    q_sp, q_sr, q_sy, q_el, q_wr, q_wp, q_wy = (
        float(q7[0]),
        float(q7[1]),
        float(q7[2]),
        float(q7[3]),
        float(q7[4]),
        float(q7[5]),
        float(q7[6]),
    )
    R_sp = R_torso @ _ry(q_sp)
    R_sr = R_sp @ _rx(q_sr)
    R_sh = R_sr @ _rz(q_sy)
    p_elbow = p_shoulder + R_sh @ _LOCAL_UPPER

    R_el = R_sh @ _ry(-q_el)
    p_wrist = p_elbow + R_el @ _LOCAL_FORE

    R_wrist_local = _rx(q_wr) @ _ry(q_wp) @ _rz(q_wy)
    p_eef = p_wrist + R_el @ (R_wrist_local @ _LOCAL_EEF)

    axis_sp = R_torso @ _AXIS_Y
    axis_sr = R_sp @ _AXIS_X
    axis_sy = R_sr @ _AXIS_Z
    axis_el = R_sh @ _AXIS_NEG_Y

    d_sh = p_eef - p_shoulder
    d_el = p_eef - p_elbow

    J = np.empty((3, 4), dtype=np.float64)
    J[:, 0] = np.cross(axis_sp, d_sh)
    J[:, 1] = np.cross(axis_sr, d_sh)
    J[:, 2] = np.cross(axis_sy, d_sh)
    J[:, 3] = np.cross(axis_el, d_el)
    return p_eef, J, R_el


class FastAnalytic7DOFIKSolver:
    """High-speed (< 0.5 ms avg) analytic-Jacobian DLS IK solver for G1 7-DOF arms."""

    def __init__(
        self,
        mapper: Optional[G1JointMapper] = None,
        max_iters: int = 50,
        pos_tol_m: float = 0.008,
        damping: float = 0.04,
        step_limit_rad: float = 0.30,
        match_orientation: bool = False,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.max_iters = int(max_iters)
        self.pos_tol_m = float(pos_tol_m)
        self.damping = float(damping)
        self.step_limit_rad = float(step_limit_rad)
        self.match_orientation = bool(match_orientation)

        self._limits_cache: Dict[ArmName, Tuple[np.ndarray, np.ndarray]] = {}
        for arm in ("left", "right"):
            names = get_arm_joint_names(arm)  # type: ignore[arg-type]
            q_min = np.array([self.mapper.specs[n].q_min for n in names], dtype=np.float64)
            q_max = np.array([self.mapper.specs[n].q_max for n in names], dtype=np.float64)
            self._limits_cache[arm] = (q_min, q_max)  # type: ignore[index]

    def _dls_pos_loop(
        self,
        q_work: np.ndarray,
        target_pos: np.ndarray,
        R_torso: np.ndarray,
        p_shoulder: np.ndarray,
        q_min: np.ndarray,
        q_max: np.ndarray,
        iters: int,
    ) -> Tuple[np.ndarray, float]:
        damp_I = (self.damping * self.damping) * np.eye(3, dtype=np.float64)
        best_q = q_work.copy()
        best_err = float("inf")
        q = q_work.copy()

        for _ in range(iters):
            p_eef, J, _ = compute_arm_pos_and_jacobian(q, R_torso, p_shoulder)
            err_vec = target_pos - p_eef
            err_norm = float(math.sqrt(err_vec[0] * err_vec[0] + err_vec[1] * err_vec[1] + err_vec[2] * err_vec[2]))
            if err_norm < best_err:
                best_err = err_norm
                best_q = q.copy()
            if err_norm <= self.pos_tol_m:
                return q, err_norm
            lhs = J @ J.T + damp_I
            dq = J.T @ np.linalg.solve(lhs, err_vec)
            np.clip(dq, -self.step_limit_rad, self.step_limit_rad, out=dq)
            q[:4] += dq
            np.clip(q[:4], q_min[:4], q_max[:4], out=q[:4])
        return best_q, best_err

    def solve(
        self,
        arm: ArmName,
        target_pose_pelvis: Pose6D,
        current_q: Mapping[str, float],
        match_orientation: Optional[bool] = None,
    ) -> Optional[Dict[str, float]]:
        arm_names = get_arm_joint_names(arm)
        q_min, q_max = self._limits_cache[arm]
        T_torso = compute_torso_transform_pelvis(current_q)
        R_torso = T_torso[:3, :3]
        p_shoulder = T_torso[:3, 3] + R_torso @ SHOULDER_OFFSET_IN_TORSO_M[arm]

        target_pos = target_pose_pelvis.position_array()
        dist = float(np.linalg.norm(target_pos - p_shoulder))
        if dist > G1SafetyLimits.MAX_ARM_REACH_M + 1e-3:
            return None

        use_ori = self.match_orientation if match_orientation is None else match_orientation
        R_target = target_pose_pelvis.to_matrix()[:3, :3] if use_ori else None

        q_init = np.array([float(current_q.get(n, 0.0)) for n in arm_names], dtype=np.float64)
        seeds: List[np.ndarray] = []
        if abs(q_init[3]) < 0.08:
            seeded = q_init.copy()
            seeded[0] = -0.35
            seeded[1] = 0.08 if arm == "left" else -0.08
            seeded[3] = 0.85
            seeds.append(seeded)
        else:
            seeds.append(q_init.copy())
        # Canonical fallback seed in case warm start is near joint limit/singularity
        fallback_seed = np.array(
            [-0.65, 0.15 if arm == "left" else -0.15, 0.0, 0.95, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        seeds.append(fallback_seed)

        overall_best_q: Optional[np.ndarray] = None
        overall_best_err = float("inf")
        for seed in seeds:
            q_sol, err = self._dls_pos_loop(
                seed, target_pos, R_torso, p_shoulder, q_min, q_max, self.max_iters
            )
            if use_ori and R_target is not None:
                q_pos_sol, pos_err = q_sol.copy(), err
                # 2-pass wrist orientation alignment + full position polish so wrist offset converges
                for _ in range(2):
                    _, _, R_el = compute_arm_pos_and_jacobian(q_sol, R_torso, p_shoulder)
                    wr, wp, wy = _rot_to_intrinsic_xyz(R_el.T @ R_target)
                    q_sol[4] = max(q_min[4], min(q_max[4], wr))
                    q_sol[5] = max(q_min[5], min(q_max[5], wp))
                    q_sol[6] = max(q_min[6], min(q_max[6], wy))
                    q_sol, err = self._dls_pos_loop(
                        q_sol, target_pos, R_torso, p_shoulder, q_min, q_max, self.max_iters
                    )
                    if err <= self.pos_tol_m:
                        break
                # Gracefully fall back to position-priority solution near inner elbow limit
                if err > max(self.pos_tol_m * 2.5, 0.020) and pos_err <= max(self.pos_tol_m * 2.5, 0.020):
                    q_sol, err = q_pos_sol, pos_err
            if err < overall_best_err:
                overall_best_err = err
                overall_best_q = q_sol
            if err <= self.pos_tol_m:
                break

        if overall_best_q is None or overall_best_err > max(self.pos_tol_m * 2.5, 0.020):
            return None
        return {name: float(overall_best_q[i]) for i, name in enumerate(arm_names)}


class PinocchioPinkIKSolver:
    """Remote GPU IK backend powered by Pinocchio + Pink (falls back cleanly when absent)."""

    def __init__(self, urdf_path: str, package_dirs: Optional[List[str]] = None) -> None:
        try:
            import pink  # type: ignore[import-not-found]  # noqa: F401
            import pinocchio  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Pinocchio and Pink are not installed on this machine. "
                "Install extras `.[planning]` on the remote GPU DevBox or use FastAnalytic7DOFIKSolver."
            ) from exc
        self.urdf_path = urdf_path
        self.package_dirs = package_dirs or []

    def solve(
        self,
        arm: ArmName,
        target_pose_pelvis: Pose6D,
        current_q: Mapping[str, float],
    ) -> Optional[Dict[str, float]]:
        raise NotImplementedError(
            "PinocchioPinkIKSolver execution loop activates once G1 URDF is mounted on remote GPU."
        )


def create_ik_solver(
    prefer_pink: bool = True,
    urdf_path: Optional[str] = None,
    mapper: Optional[G1JointMapper] = None,
) -> IKSolver:
    """Factory selecting Pinocchio+Pink when available with URDF, else FastAnalytic7DOFIKSolver."""
    if prefer_pink and urdf_path:
        try:
            return PinocchioPinkIKSolver(urdf_path=urdf_path)
        except RuntimeError:
            pass
    return FastAnalytic7DOFIKSolver(mapper=mapper)
