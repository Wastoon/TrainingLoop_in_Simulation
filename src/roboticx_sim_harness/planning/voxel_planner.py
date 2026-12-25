"""3D voxel/primitive collision avoidance planner (cuRobo interface + RRT-Connect fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from roboticx_sim_harness.core.g1_specs import (
    ArmName,
    G1JointMapper,
    compute_arm_fk_pelvis,
    get_arm_joint_names,
)
from roboticx_sim_harness.core.schemas import Pose6D
from roboticx_sim_harness.planning.pink_ik import FastAnalytic7DOFIKSolver, IKSolver


def _quat_wxyz_to_rotmat(quat_wxyz: Tuple[float, float, float, float]) -> np.ndarray:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class BoxObstacle:
    name: str
    center_xyz: Tuple[float, float, float]
    half_extents_xyz: Tuple[float, float, float]
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def distance_to_point(self, p: np.ndarray) -> float:
        c = np.asarray(self.center_xyz, dtype=np.float64)
        h = np.asarray(self.half_extents_xyz, dtype=np.float64)
        rel = p - c
        if self.quat_wxyz != (1.0, 0.0, 0.0, 0.0):
            rot = _quat_wxyz_to_rotmat(self.quat_wxyz)
            rel = rot.T @ rel
        d = np.abs(rel) - h
        outside = float(np.linalg.norm(np.maximum(d, 0.0)))
        inside = float(min(max(d[0], d[1], d[2]), 0.0))
        return outside + inside


@dataclass
class ESDFGrid:
    """Axis-aligned 3D Euclidean signed distance field (ESDF) grid."""

    origin_xyz: Tuple[float, float, float]
    voxel_size_m: float
    sdf: np.ndarray  # float (nx, ny, nz)
    T_grid_from_query: Optional[np.ndarray] = None  # optional 4x4 query->grid frame transform

    @classmethod
    def from_npz(cls, path: Union[str, Path]) -> "ESDFGrid":
        data = np.load(str(path), allow_pickle=False)
        try:
            origin = None
            for k in ("origin", "origin_xyz", "min_bound", "bounds_min"):
                if k in data.files:
                    origin = tuple(float(v) for v in np.ravel(data[k])[:3])
                    break
            voxel_size = None
            for k in ("voxel_size", "voxel_size_m", "resolution"):
                if k in data.files:
                    voxel_size = float(np.ravel(data[k])[0])
                    break
            sdf = None
            for k in ("sdf", "esdf", "distance", "grid", "values"):
                if k in data.files:
                    sdf = np.asarray(data[k], dtype=np.float64)
                    break
        finally:
            data.close()
        if origin is None or voxel_size is None or sdf is None or sdf.ndim != 3:
            raise ValueError(
                f"ESDF npz at {path} must contain 3D sdf, origin, and voxel_size arrays."
            )
        return cls(origin_xyz=origin, voxel_size_m=voxel_size, sdf=sdf)

    def distance_to_point(self, p: np.ndarray) -> float:
        pt = np.asarray(p, dtype=np.float64)
        if self.T_grid_from_query is not None:
            pt = self.T_grid_from_query[:3, :3] @ pt + self.T_grid_from_query[:3, 3]
        origin = np.asarray(self.origin_xyz, dtype=np.float64)
        coord = (pt - origin) / float(self.voxel_size_m) - 0.5
        nx, ny, nz = self.sdf.shape
        if nx == 0 or ny == 0 or nz == 0:
            return 10.0
        # Clamp inside grid for trilinear interpolation, then add exterior distance if outside
        clamped = np.array(
            [
                max(0.0, min(float(nx - 1), float(coord[0]))),
                max(0.0, min(float(ny - 1), float(coord[1]))),
                max(0.0, min(float(nz - 1), float(coord[2]))),
            ],
            dtype=np.float64,
        )
        i0 = int(math.floor(clamped[0]))
        j0 = int(math.floor(clamped[1]))
        k0 = int(math.floor(clamped[2]))
        i1 = min(i0 + 1, nx - 1)
        j1 = min(j0 + 1, ny - 1)
        k1 = min(k0 + 1, nz - 1)
        tx = clamped[0] - i0
        ty = clamped[1] - j0
        tz = clamped[2] - k0

        c000 = float(self.sdf[i0, j0, k0])
        c100 = float(self.sdf[i1, j0, k0])
        c010 = float(self.sdf[i0, j1, k0])
        c110 = float(self.sdf[i1, j1, k0])
        c001 = float(self.sdf[i0, j0, k1])
        c101 = float(self.sdf[i1, j0, k1])
        c011 = float(self.sdf[i0, j1, k1])
        c111 = float(self.sdf[i1, j1, k1])
        c00 = c000 * (1.0 - tx) + c100 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        val = c0 * (1.0 - tz) + c1 * tz
        ext_dist = float(np.linalg.norm((coord - clamped) * float(self.voxel_size_m)))
        return val + ext_dist if ext_dist > 0.0 else val


@dataclass(frozen=True)
class SphereObstacle:
    name: str
    center_xyz: Tuple[float, float, float]
    radius_m: float

    def distance_to_point(self, p: np.ndarray) -> float:
        c = np.asarray(self.center_xyz, dtype=np.float64)
        return float(np.linalg.norm(p - c) - self.radius_m)


@dataclass
class VoxelGrid:
    """Axis-aligned binary 3D occupancy grid in pelvis frame."""

    origin_xyz: Tuple[float, float, float]
    voxel_size_m: float
    occupancy: np.ndarray  # bool (nx, ny, nz)

    def distance_to_point(self, p: np.ndarray) -> float:
        origin = np.asarray(self.origin_xyz, dtype=np.float64)
        idx = np.floor((p - origin) / self.voxel_size_m).astype(np.int64)
        shape = self.occupancy.shape
        if (
            0 <= idx[0] < shape[0]
            and 0 <= idx[1] < shape[1]
            and 0 <= idx[2] < shape[2]
        ):
            if self.occupancy[idx[0], idx[1], idx[2]]:
                return -self.voxel_size_m * 0.5
        # Nearest occupied voxel distance (fast when grid is modest)
        occ_indices = np.argwhere(self.occupancy)
        if occ_indices.size == 0:
            return 10.0
        centers = origin + (occ_indices + 0.5) * self.voxel_size_m
        dists = np.linalg.norm(centers - p, axis=1) - 0.5 * self.voxel_size_m * math.sqrt(3.0)
        return float(np.min(dists))


@dataclass
class PlanningScene:
    """3D obstacle representation shared by planner and MuJoCo dry-run gate."""

    boxes: List[BoxObstacle] = field(default_factory=list)
    spheres: List[SphereObstacle] = field(default_factory=list)
    voxel_grid: Optional[VoxelGrid] = None
    esdf: Optional[ESDFGrid] = None
    clearance_margin_m: float = 0.025

    def is_empty(self) -> bool:
        if self.boxes or self.spheres:
            return False
        if self.voxel_grid is not None and bool(np.any(self.voxel_grid.occupancy)):
            return False
        if self.esdf is not None and self.esdf.sdf.size > 0:
            return False
        return True

    def min_distance_to_point(self, p: np.ndarray) -> float:
        best = 10.0
        for box in self.boxes:
            best = min(best, box.distance_to_point(p))
        for sph in self.spheres:
            best = min(best, sph.distance_to_point(p))
        if self.voxel_grid is not None:
            best = min(best, self.voxel_grid.distance_to_point(p))
        if self.esdf is not None and self.esdf.sdf.size > 0:
            best = min(best, self.esdf.distance_to_point(p))
        return best

    def segment_min_distance(
        self, p0: np.ndarray, p1: np.ndarray, samples: int = 6
    ) -> float:
        best = 10.0
        for alpha in np.linspace(0.0, 1.0, samples):
            pt = p0 + float(alpha) * (p1 - p0)
            best = min(best, self.min_distance_to_point(pt))
            if best < 0.0:
                return best
        return best

    def obstacle_envelope_center(self) -> Optional[np.ndarray]:
        pts: List[np.ndarray] = []
        for b in self.boxes:
            pts.append(np.asarray(b.center_xyz, dtype=np.float64))
        for s in self.spheres:
            pts.append(np.asarray(s.center_xyz, dtype=np.float64))
        if self.voxel_grid is not None and bool(np.any(self.voxel_grid.occupancy)):
            occ = np.argwhere(self.voxel_grid.occupancy)
            origin = np.asarray(self.voxel_grid.origin_xyz, dtype=np.float64)
            pts.append(origin + (occ.mean(axis=0) + 0.5) * self.voxel_grid.voxel_size_m)
        if not pts:
            return None
        return np.mean(np.stack(pts, axis=0), axis=0)


@dataclass
class MotionPlanResult:
    success: bool
    waypoints: List[Dict[str, float]]
    planning_time_ms: float
    planner_used: str
    message: str = "OK"
    min_clearance_m: float = 1.0


def arm_scene_clearance_m(
    arm: ArmName,
    q_arm: Mapping[str, float],
    q_full_base: Mapping[str, float],
    scene: PlanningScene,
) -> float:
    """Minimum surface clearance (m) between arm capsules and PlanningScene obstacles."""
    if scene.is_empty():
        return 10.0
    q_eval = dict(q_full_base)
    q_eval.update(q_arm)
    fk = compute_arm_fk_pelvis(arm, q_eval)
    p_sh = fk["shoulder"][:3, 3]
    p_el = fk["elbow"][:3, 3]
    p_wr = fk["wrist"][:3, 3]
    p_eef = fk["eef"][:3, 3]

    d_upper = scene.segment_min_distance(p_sh, p_el, samples=5) - 0.030
    d_fore = scene.segment_min_distance(p_el, p_wr, samples=5) - 0.026
    d_hand = scene.min_distance_to_point(p_eef) - 0.032
    return min(d_upper, d_fore, d_hand)


class VoxelCollisionAvoidancePlanner:
    """Collision-free arm planner: direct check -> workspace via-points -> RRT-Connect."""

    def __init__(
        self,
        mapper: Optional[G1JointMapper] = None,
        ik_solver: Optional[IKSolver] = None,
        max_rrt_iters: int = 250,
        step_size_rad: float = 0.22,
        seed: int = 42,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.ik_solver: IKSolver = ik_solver or FastAnalytic7DOFIKSolver(mapper=self.mapper)
        self.max_rrt_iters = int(max_rrt_iters)
        self.step_size_rad = float(step_size_rad)
        self.seed = int(seed)

    def _is_q_valid(
        self,
        arm: ArmName,
        arm_names: Tuple[str, ...],
        q_vec: np.ndarray,
        q_full_base: Mapping[str, float],
        scene: PlanningScene,
    ) -> Tuple[bool, float]:
        q_arm = {n: float(q_vec[i]) for i, n in enumerate(arm_names)}
        clearance = arm_scene_clearance_m(arm, q_arm, q_full_base, scene)
        return clearance >= scene.clearance_margin_m, clearance

    def _edge_valid(
        self,
        arm: ArmName,
        arm_names: Tuple[str, ...],
        q0: np.ndarray,
        q1: np.ndarray,
        q_full_base: Mapping[str, float],
        scene: PlanningScene,
        substeps: int = 8,
    ) -> Tuple[bool, float]:
        min_cl = 10.0
        for i in range(substeps + 1):
            alpha = i / substeps
            q_mid = q0 + alpha * (q1 - q0)
            ok, cl = self._is_q_valid(arm, arm_names, q_mid, q_full_base, scene)
            min_cl = min(min_cl, cl)
            if not ok:
                return False, min_cl
        return True, min_cl

    def _shortcut_path(
        self,
        arm: ArmName,
        arm_names: Tuple[str, ...],
        path: List[np.ndarray],
        q_full_base: Mapping[str, float],
        scene: PlanningScene,
    ) -> List[np.ndarray]:
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        idx = 0
        while idx < len(path) - 1:
            jumped = len(path) - 1
            while jumped > idx + 1:
                ok, _ = self._edge_valid(
                    arm, arm_names, path[idx], path[jumped], q_full_base, scene, substeps=10
                )
                if ok:
                    break
                jumped -= 1
            simplified.append(path[jumped])
            idx = jumped
        return simplified

    def _resample_path(
        self,
        arm_names: Tuple[str, ...],
        path: List[np.ndarray],
        q_full_base: Mapping[str, float],
        segment_steps: int = 6,
    ) -> List[Dict[str, float]]:
        waypoints: List[Dict[str, float]] = []
        for s_idx in range(len(path) - 1):
            q0, q1 = path[s_idx], path[s_idx + 1]
            for step in range(1, segment_steps + 1):
                alpha = step / segment_steps
                q_mid = q0 + alpha * (q1 - q0)
                wp = dict(q_full_base)
                for j_i, jname in enumerate(arm_names):
                    wp[jname] = float(q_mid[j_i])
                waypoints.append(wp)
        if not waypoints:
            wp = dict(q_full_base)
            for j_i, jname in enumerate(arm_names):
                wp[jname] = float(path[-1][j_i])
            waypoints.append(wp)
        return waypoints

    def plan_arm_path(
        self,
        arm: ArmName,
        start_q_full: Mapping[str, float],
        goal_q_arm: Mapping[str, float],
        scene: PlanningScene,
    ) -> MotionPlanResult:
        t0 = time.perf_counter()
        arm_names = get_arm_joint_names(arm)
        q_start = np.array([float(start_q_full.get(n, 0.0)) for n in arm_names], dtype=np.float64)
        q_goal = np.array([float(goal_q_arm[n]) for n in arm_names], dtype=np.float64)
        q_min = np.array([self.mapper.specs[n].q_min for n in arm_names], dtype=np.float64)
        q_max = np.array([self.mapper.specs[n].q_max for n in arm_names], dtype=np.float64)

        if scene.is_empty():
            wps = self._resample_path(arm_names, [q_start, q_goal], start_q_full, segment_steps=8)
            return MotionPlanResult(
                success=True,
                waypoints=wps,
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                planner_used="direct_linear",
                min_clearance_m=10.0,
            )

        ok_s, cl_s = self._is_q_valid(arm, arm_names, q_start, start_q_full, scene)
        ok_g, cl_g = self._is_q_valid(arm, arm_names, q_goal, start_q_full, scene)
        if not ok_s:
            return MotionPlanResult(
                success=False,
                waypoints=[],
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                planner_used="voxel_rrt_connect",
                message=f"Start configuration in collision (clearance={cl_s:.3f} m).",
                min_clearance_m=cl_s,
            )
        if not ok_g:
            return MotionPlanResult(
                success=False,
                waypoints=[],
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                planner_used="voxel_rrt_connect",
                message=f"Goal configuration in collision (clearance={cl_g:.3f} m).",
                min_clearance_m=cl_g,
            )

        # 1. Direct path check
        ok_direct, cl_direct = self._edge_valid(
            arm, arm_names, q_start, q_goal, start_q_full, scene, substeps=10
        )
        if ok_direct:
            wps = self._resample_path(arm_names, [q_start, q_goal], start_q_full, segment_steps=8)
            return MotionPlanResult(
                success=True,
                waypoints=wps,
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                planner_used="direct_verified",
                min_clearance_m=cl_direct,
            )

        # 2. Guided workspace via-point probing around obstacle envelope
        env_center = scene.obstacle_envelope_center()
        if env_center is not None:
            side_sign = 1.0 if arm == "left" else -1.0
            offsets = (
                np.array([0.0, side_sign * 0.14, 0.08]),
                np.array([0.0, 0.0, 0.16]),
                np.array([-0.06, side_sign * 0.16, 0.0]),
                np.array([0.0, 0.0, -0.15]),
                np.array([0.04, -side_sign * 0.12, 0.10]),
            )
            for off in offsets:
                via_pos = env_center + off
                via_pose = Pose6D(x=float(via_pos[0]), y=float(via_pos[1]), z=float(via_pos[2]))
                q_via_dict = self.ik_solver.solve(arm, via_pose, start_q_full)
                if q_via_dict is None:
                    continue
                q_via = np.array([q_via_dict[n] for n in arm_names], dtype=np.float64)
                ok1, cl1 = self._edge_valid(
                    arm, arm_names, q_start, q_via, start_q_full, scene, substeps=10
                )
                if not ok1:
                    continue
                ok2, cl2 = self._edge_valid(
                    arm, arm_names, q_via, q_goal, start_q_full, scene, substeps=10
                )
                if ok2:
                    wps = self._resample_path(
                        arm_names, [q_start, q_via, q_goal], start_q_full, segment_steps=6
                    )
                    return MotionPlanResult(
                        success=True,
                        waypoints=wps,
                        planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                        planner_used="voxel_via_point",
                        min_clearance_m=min(cl1, cl2),
                    )

        # 3. Deterministic bi-directional RRT-Connect in 4-DOF arm position space
        rng = np.random.default_rng(self.seed)
        tree_a_nodes: List[np.ndarray] = [q_start]
        tree_a_parent: List[int] = [-1]
        tree_b_nodes: List[np.ndarray] = [q_goal]
        tree_b_parent: List[int] = [-1]
        swapped = False

        for _ in range(self.max_rrt_iters):
            if rng.random() < 0.25:
                q_rand = tree_b_nodes[0].copy()
            else:
                q_rand = rng.uniform(q_min, q_max)
                q_rand[4:] = q_goal[4:]

            # Extend tree A toward q_rand
            dists_a = [float(np.linalg.norm(n[:4] - q_rand[:4])) for n in tree_a_nodes]
            near_a = int(np.argmin(dists_a))
            diff = q_rand[:4] - tree_a_nodes[near_a][:4]
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                continue
            step = min(self.step_size_rad, d)
            q_new = tree_a_nodes[near_a].copy()
            q_new[:4] = np.clip(q_new[:4] + (diff / d) * step, q_min[:4], q_max[:4])
            q_new[4:] = 0.5 * (q_start[4:] + q_goal[4:])

            ok_ext, _ = self._edge_valid(
                arm, arm_names, tree_a_nodes[near_a], q_new, start_q_full, scene, substeps=5
            )
            if not ok_ext:
                tree_a_nodes, tree_b_nodes = tree_b_nodes, tree_a_nodes
                tree_a_parent, tree_b_parent = tree_b_parent, tree_a_parent
                swapped = not swapped
                continue

            idx_new = len(tree_a_nodes)
            tree_a_nodes.append(q_new)
            tree_a_parent.append(near_a)

            # Try connecting tree B to q_new
            dists_b = [float(np.linalg.norm(n[:4] - q_new[:4])) for n in tree_b_nodes]
            near_b = int(np.argmin(dists_b))
            cur_b = near_b
            connected = False
            for _ in range(10):
                diff_b = q_new[:4] - tree_b_nodes[cur_b][:4]
                db = float(np.linalg.norm(diff_b))
                if db <= self.step_size_rad:
                    ok_conn, _ = self._edge_valid(
                        arm, arm_names, tree_b_nodes[cur_b], q_new, start_q_full, scene, substeps=5
                    )
                    if ok_conn:
                        connected = True
                    break
                q_step = tree_b_nodes[cur_b].copy()
                q_step[:4] = np.clip(
                    q_step[:4] + (diff_b / db) * self.step_size_rad, q_min[:4], q_max[:4]
                )
                ok_step, _ = self._edge_valid(
                    arm, arm_names, tree_b_nodes[cur_b], q_step, start_q_full, scene, substeps=5
                )
                if not ok_step:
                    break
                new_b_idx = len(tree_b_nodes)
                tree_b_nodes.append(q_step)
                tree_b_parent.append(cur_b)
                cur_b = new_b_idx

            if connected:
                path_a: List[np.ndarray] = []
                i = idx_new
                while i != -1:
                    path_a.append(tree_a_nodes[i])
                    i = tree_a_parent[i]
                path_a.reverse()

                path_b: List[np.ndarray] = []
                j = cur_b
                while j != -1:
                    path_b.append(tree_b_nodes[j])
                    j = tree_b_parent[j]

                full_path = path_a + path_b
                if swapped:
                    full_path.reverse()
                full_path[0] = q_start
                full_path[-1] = q_goal
                short = self._shortcut_path(arm, arm_names, full_path, start_q_full, scene)
                min_cl = 10.0
                for k in range(len(short) - 1):
                    _, cl_seg = self._edge_valid(
                        arm, arm_names, short[k], short[k + 1], start_q_full, scene, substeps=8
                    )
                    min_cl = min(min_cl, cl_seg)
                wps = self._resample_path(arm_names, short, start_q_full, segment_steps=6)
                return MotionPlanResult(
                    success=True,
                    waypoints=wps,
                    planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                    planner_used="voxel_rrt_connect",
                    min_clearance_m=min_cl,
                )

            tree_a_nodes, tree_b_nodes = tree_b_nodes, tree_a_nodes
            tree_a_parent, tree_b_parent = tree_b_parent, tree_a_parent
            swapped = not swapped

        return MotionPlanResult(
            success=False,
            waypoints=[],
            planning_time_ms=(time.perf_counter() - t0) * 1000.0,
            planner_used="voxel_rrt_connect",
            message="Failed to find collision-free path within RRT iteration budget.",
            min_clearance_m=min(cl_s, cl_g),
        )


class CuRoboMotionPlanner:
    """Remote GPU cuRobo planner wrapper (falls back cleanly to VoxelCollisionAvoidancePlanner)."""

    def __init__(self) -> None:
        try:
            import curobo  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "cuRobo is not installed on this machine. "
                "Install cuRobo on the remote GPU DevBox or use VoxelCollisionAvoidancePlanner."
            ) from exc

    def plan_arm_path(
        self,
        arm: ArmName,
        start_q_full: Mapping[str, float],
        goal_q_arm: Mapping[str, float],
        scene: PlanningScene,
    ) -> MotionPlanResult:
        raise NotImplementedError(
            "CuRoboMotionPlanner execution activates once G1 URDF & cuRobo config are mounted on remote GPU."
        )


def create_motion_planner(
    prefer_curobo: bool = True,
    mapper: Optional[G1JointMapper] = None,
    ik_solver: Optional[IKSolver] = None,
) -> VoxelCollisionAvoidancePlanner:
    """Factory returning cuRobo when available on remote GPU, else local voxel RRT-Connect."""
    if prefer_curobo:
        try:
            return CuRoboMotionPlanner()  # type: ignore[return-value]
        except RuntimeError:
            pass
    return VoxelCollisionAvoidancePlanner(mapper=mapper, ik_solver=ik_solver)
