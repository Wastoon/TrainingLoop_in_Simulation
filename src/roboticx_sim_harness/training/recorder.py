"""20-50Hz DDS sidecar episode recorder & LeRobot / HDF5 dataset exporter."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.core.g1_specs import (
    G1_JOINT_SPECS,
    G1SafetyLimits,
    UPPER_BODY_JOINT_NAMES,
)
from roboticx_sim_harness.training.curriculum import CurriculumTask, JudgeResult

try:
    import h5py  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS fallback
    h5py = None


@dataclass
class RecordedFrame:
    timestamp_s: float
    state_q: np.ndarray  # (17,)
    state_dq: np.ndarray  # (17,)
    state_tau: np.ndarray  # (17,)
    action_q: np.ndarray  # (17,)
    torque_ratio: float
    leg_isolated: bool
    camera_refs: Dict[str, str] = field(default_factory=dict)


@dataclass
class TrajectoryCleanlinessReport:
    episode_id: str
    clean: bool
    rejection_reasons: List[str]
    frame_count: int
    duration_s: float


class SidecarEpisodeRecorder:
    """Records synchronized 20-50Hz upper-body state/action streams from DDS bridge."""

    def __init__(self, recording_hz: float = 30.0) -> None:
        hz = float(recording_hz)
        if not (20.0 <= hz <= 50.0):
            raise ValueError(f"recording_hz must be within [20.0, 50.0], got {hz}.")
        self.recording_hz = hz
        self.dt_s = 1.0 / hz
        self._episode_id: Optional[str] = None
        self._task: Optional[CurriculumTask] = None
        self._frames: List[RecordedFrame] = []

    def start_episode(self, episode_id: str, task: CurriculumTask) -> None:
        self._episode_id = episode_id
        self._task = task
        self._frames = []

    @property
    def frames(self) -> List[RecordedFrame]:
        return list(self._frames)

    def capture_step(
        self,
        dds_bridge: UnitreeDDSBridge,
        action_q_dict: Optional[Mapping[str, float]] = None,
        camera_refs: Optional[Mapping[str, str]] = None,
        repeat_ticks: int = 1,
    ) -> None:
        low = dds_bridge.get_lowstate()
        q_arr = np.array([float(low["upper_body_q"][n]) for n in UPPER_BODY_JOINT_NAMES], dtype=np.float32)
        dq_arr = np.array([float(low["upper_body_dq"][n]) for n in UPPER_BODY_JOINT_NAMES], dtype=np.float32)
        tau_arr = np.array([float(low["upper_body_tau"][n]) for n in UPPER_BODY_JOINT_NAMES], dtype=np.float32)
        if action_q_dict is not None:
            act_arr = np.array(
                [float(action_q_dict.get(n, low["upper_body_q"][n])) for n in UPPER_BODY_JOINT_NAMES],
                dtype=np.float32,
            )
        else:
            act_arr = q_arr.copy()

        torque_ratio = max(
            abs(float(low["upper_body_tau"][n])) / G1_JOINT_SPECS[n].torque_limit_nm
            for n in UPPER_BODY_JOINT_NAMES
        )
        leg_isolated = all(abs(float(v)) <= 1e-6 for v in low["leg_q"].values())
        refs = dict(camera_refs or {})

        base_ts = float(low.get("timestamp_s", time.time()))
        for k in range(max(1, int(repeat_ticks))):
            self._frames.append(
                RecordedFrame(
                    timestamp_s=base_ts + k * self.dt_s,
                    state_q=q_arr.copy(),
                    state_dq=dq_arr.copy(),
                    state_tau=tau_arr.copy(),
                    action_q=act_arr.copy(),
                    torque_ratio=float(torque_ratio),
                    leg_isolated=leg_isolated,
                    camera_refs=dict(refs),
                )
            )

    def validate_cleanliness(
        self,
        judge_result: JudgeResult,
        min_frames: int = 5,
    ) -> TrajectoryCleanlinessReport:
        reasons: List[str] = []
        if not judge_result.success:
            reasons.append(f"judge_failed: {judge_result.reason}")
        if len(self._frames) < min_frames:
            reasons.append(f"too_few_frames: {len(self._frames)} < {min_frames}")
        for idx, fr in enumerate(self._frames):
            if not (
                np.all(np.isfinite(fr.state_q))
                and np.all(np.isfinite(fr.state_dq))
                and np.all(np.isfinite(fr.action_q))
            ):
                reasons.append(f"nan_or_inf_at_frame_{idx}")
                break
            if not fr.leg_isolated:
                reasons.append(f"leg_isolation_violation_at_frame_{idx}")
                break
            if fr.torque_ratio > G1SafetyLimits.MAX_TORQUE_RATIO:
                reasons.append(f"torque_ratio_exceeded_at_frame_{idx}: {fr.torque_ratio:.3f}")
                break
        duration_s = round(len(self._frames) * self.dt_s, 4)
        return TrajectoryCleanlinessReport(
            episode_id=self._episode_id or "unknown",
            clean=len(reasons) == 0,
            rejection_reasons=reasons,
            frame_count=len(self._frames),
            duration_s=duration_s,
        )

    def build_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "timestamps": np.array([f.timestamp_s for f in self._frames], dtype=np.float64),
            "observation.state": np.stack([f.state_q for f in self._frames], axis=0),
            "observation.velocity": np.stack([f.state_dq for f in self._frames], axis=0),
            "observation.effort": np.stack([f.state_tau for f in self._frames], axis=0),
            "action": np.stack([f.action_q for f in self._frames], axis=0),
        }

    def ingest_upper_body_trajectory(
        self,
        q_seq: np.ndarray,
        dq_seq: np.ndarray,
        act_seq: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        tau_seq: Optional[np.ndarray] = None,
        camera_refs: Optional[Mapping[str, str]] = None,
        leg_isolated: bool = True,
    ) -> int:
        """Ingest a 17-DoF upper-body trajectory recorded directly from pure-physics simulation."""
        q_arr = np.asarray(q_seq, dtype=np.float32)
        dq_arr = np.asarray(dq_seq, dtype=np.float32)
        act_arr = np.asarray(act_seq, dtype=np.float32)
        if q_arr.ndim != 2 or q_arr.shape[1] != len(UPPER_BODY_JOINT_NAMES):
            raise ValueError(
                f"Expected q_seq shape (T, {len(UPPER_BODY_JOINT_NAMES)}), got {q_arr.shape}."
            )
        t_steps = int(q_arr.shape[0])
        if dq_arr.shape != q_arr.shape or act_arr.shape != q_arr.shape:
            raise ValueError("dq_seq and act_seq must match q_seq shape.")
        ts_arr = (
            np.asarray(timestamps, dtype=np.float64)
            if timestamps is not None
            else np.arange(t_steps, dtype=np.float64) * self.dt_s
        )
        tau_arr = (
            np.asarray(tau_seq, dtype=np.float32)
            if tau_seq is not None
            else np.zeros_like(q_arr, dtype=np.float32)
        )
        limits = np.array(
            [G1_JOINT_SPECS[n].torque_limit_nm for n in UPPER_BODY_JOINT_NAMES],
            dtype=np.float32,
        )
        refs = dict(camera_refs or {})
        for i in range(t_steps):
            torque_ratio = float(np.max(np.abs(tau_arr[i]) / np.maximum(limits, 1e-6)))
            self._frames.append(
                RecordedFrame(
                    timestamp_s=float(ts_arr[i]),
                    state_q=q_arr[i].copy(),
                    state_dq=dq_arr[i].copy(),
                    state_tau=tau_arr[i].copy(),
                    action_q=act_arr[i].copy(),
                    torque_ratio=torque_ratio,
                    leg_isolated=bool(leg_isolated),
                    camera_refs=dict(refs),
                )
            )
        return t_steps


class LeRobotDatasetExporter:
    """Exports verified clean episodes into LeRobot/HDF5-compatible dataset layout."""

    def __init__(self, output_dir: Union[str, Path], fps: float = 30.0) -> None:
        self.output_dir = Path(output_dir)
        self.meta_dir = self.output_dir / "meta"
        self.data_dir = self.output_dir / "data"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._episodes_meta: List[Dict[str, Any]] = []
        self._tasks_seen: Dict[str, int] = {}
        self._total_frames: int = 0

    @property
    def total_episodes(self) -> int:
        return len(self._episodes_meta)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def export_clean_episode(
        self,
        recorder: SidecarEpisodeRecorder,
        task: CurriculumTask,
        judge_result: JudgeResult,
    ) -> Optional[Path]:
        report = recorder.validate_cleanliness(judge_result)
        if not report.clean:
            return None

        ep_idx = len(self._episodes_meta)
        arrays = recorder.build_arrays()
        if h5py is not None:
            ep_path = self.data_dir / f"episode_{ep_idx:04d}.hdf5"
            with h5py.File(str(ep_path), "w") as hf:
                for key, val in arrays.items():
                    hf.create_dataset(key, data=val, compression="gzip")
                hf.attrs["episode_id"] = report.episode_id
                hf.attrs["task_family"] = task.task_family
                hf.attrs["instruction"] = task.instruction
        else:
            ep_path = self.data_dir / f"episode_{ep_idx:04d}.npz"
            np.savez_compressed(str(ep_path), **arrays)

        if task.task_family not in self._tasks_seen:
            self._tasks_seen[task.task_family] = len(self._tasks_seen)

        self._episodes_meta.append(
            {
                "episode_index": ep_idx,
                "episode_id": report.episode_id,
                "task_id": task.task_id,
                "task_family": task.task_family,
                "task_index": self._tasks_seen[task.task_family],
                "instruction": task.instruction,
                "length": report.frame_count,
                "duration_s": report.duration_s,
                "file": ep_path.name,
                "format": "hdf5" if h5py is not None else "npz",
            }
        )
        self._total_frames += report.frame_count
        self._write_metadata()
        return ep_path

    def _write_metadata(self) -> None:
        info = {
            "robot_type": "unitree_g1_29dof",
            "control_joints": list(UPPER_BODY_JOINT_NAMES),
            "fps": self.fps,
            "total_episodes": len(self._episodes_meta),
            "total_frames": self._total_frames,
            "storage_format": "hdf5" if h5py is not None else "npz_lerobot_schema",
            "cameras": ["head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"],
            "features": {
                "observation.state": {"dtype": "float32", "shape": [17]},
                "observation.velocity": {"dtype": "float32", "shape": [17]},
                "observation.effort": {"dtype": "float32", "shape": [17]},
                "action": {"dtype": "float32", "shape": [17]},
            },
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        (self.meta_dir / "episodes.jsonl").write_text(
            "\n".join(json.dumps(e) for e in self._episodes_meta) + "\n", encoding="utf-8"
        )
        tasks_lines = [
            json.dumps({"task_index": idx, "task_family": fam})
            for fam, idx in sorted(self._tasks_seen.items(), key=lambda x: x[1])
        ]
        (self.meta_dir / "tasks.jsonl").write_text("\n".join(tasks_lines) + "\n", encoding="utf-8")

    @staticmethod
    def load_clean_episodes(dataset_dir: Union[str, Path]) -> List[Dict[str, Any]]:
        """Load all exported clean episodes (supports both HDF5 and NPZ fallback)."""
        root = Path(dataset_dir)
        ep_meta_path = root / "meta" / "episodes.jsonl"
        if not ep_meta_path.exists():
            return []
        loaded: List[Dict[str, Any]] = []
        for line in ep_meta_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            meta = json.loads(line)
            file_path = root / "data" / meta["file"]
            if meta["format"] == "hdf5" and h5py is not None:
                with h5py.File(str(file_path), "r") as hf:
                    arrays = {k: np.array(hf[k]) for k in hf.keys()}
            else:
                with np.load(str(file_path)) as npz:
                    arrays = {k: np.array(npz[k]) for k in npz.files}
            loaded.append({"meta": meta, "arrays": arrays})
        return loaded
