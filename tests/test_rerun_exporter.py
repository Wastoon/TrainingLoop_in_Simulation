"""Unit tests for Rerun.io (.rrd) exporter modeled after OmniEmbodiedAISimulation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.training import (  # noqa: E402
    G1_29_INSPIRE_BONES,
    export_episode_to_rrd,
    export_flywheel_run_to_rerun,
)
from roboticx_sim_harness.training import rerun_exporter  # noqa: E402


class _FakeRR:
    class ViewCoordinates:
        RIGHT_HAND_Z_UP = "RIGHT_HAND_Z_UP"

    class MediaType:
        MARKDOWN = "text/markdown"

    def __init__(self) -> None:
        self.init_calls = []
        self.save_calls = []
        self.logs = []
        self.times = []

    def init(self, app_id: str, spawn: bool = False) -> None:
        self.init_calls.append((app_id, spawn))

    def save(self, path: str) -> None:
        self.save_calls.append(path)
        Path(path).write_bytes(b"RRD_FAKE_PAYLOAD")

    def set_time(self, name: str, **kwargs) -> None:
        self.times.append((name, kwargs))

    def log(self, entity: str, payload, static: bool = False) -> None:
        self.logs.append((entity, payload, static))

    def Boxes3D(self, **kwargs):
        return ("Boxes3D", kwargs)

    def LineStrips3D(self, strips, **kwargs):
        return ("LineStrips3D", strips, kwargs)

    def Scalars(self, val):
        return ("Scalars", val)

    def TextLog(self, text: str):
        return ("TextLog", text)

    def TextDocument(self, text: str, media_type: str = ""):
        return ("TextDocument", text, media_type)

    def Image(self, arr):
        return types.SimpleNamespace(compress=lambda jpeg_quality=75: ("Image", arr.shape, jpeg_quality))


def _make_sample_npz(path: Path, object_id: str = "am134_38_paper_bag_001") -> None:
    T = 5
    body_names = sorted({n for pair in G1_29_INSPIRE_BONES for n in pair})
    B = len(body_names)
    body_pos = np.zeros((T, B, 3), dtype=np.float32)
    body_pos[:, :, 2] = np.linspace(0.75, 0.90, T)[:, None]
    box_pos = np.zeros((T, 3), dtype=np.float32)
    box_pos[:, 0] = 0.8
    box_pos[:, 2] = np.linspace(1.05, 1.18, T)
    joint_names_41 = np.array([f"j{i}" for i in range(41)], dtype=object)
    joint_names_41[14] = "waist_pitch_joint"
    joint_names_41[15] = "left_shoulder_pitch_joint"
    np.savez_compressed(
        str(path),
        qpos_41=np.zeros((T, 41), dtype=np.float32),
        body_pos=body_pos,
        base_pos=np.column_stack([np.zeros(T), np.zeros(T), np.full(T, 0.77, dtype=np.float32)]),
        box_pos=box_pos,
        holding_flag=np.array([0, 0, 1, 1, 1], dtype=np.int8),
        finger_aperture_cm=np.linspace(9.0, 4.0, T, dtype=np.float32),
        phase_labels=np.array(["dock", "pregrasp", "squeeze", "lift", "hold"], dtype=object),
        joint_names_41=joint_names_41,
        body_names=np.array(body_names, dtype=object),
        object_id=np.array([object_id], dtype=object),
    )


class TestRerunExporter(unittest.TestCase):
    def test_requires_rerun_sdk_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "ep.npz"
            _make_sample_npz(npz)
            with patch.object(rerun_exporter, "rr_default", None):
                with self.assertRaises(RuntimeError) as ctx:
                    export_episode_to_rrd(npz, Path(tmp) / "ep.rrd")
            self.assertIn("rerun-sdk", str(ctx.exception))

    def test_export_episode_logs_expected_hierarchy(self) -> None:
        fake = _FakeRR()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz = root / "ep.npz"
            _make_sample_npz(npz)
            cdir = root / "compiled"
            cdir.mkdir()
            (cdir / "compiled_scene.json").write_text(
                json.dumps(
                    {
                        "surfaces": [{"id": "counter", "center": [0, 0, 0.9], "half_size": [1, 0.5, 0.05]}],
                        "voxel_colliders": [{"center": [0, 0, 0.5], "half_size": [0.5, 0.5, 0.5]}],
                        "interactive_objects": [
                            {"id": "am134_38_paper_bag_001", "half_size": [0.1, 0.11, 0.17]}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            info = export_episode_to_rrd(
                traj_npz_path=npz,
                out_rrd_path=root / "ep.rrd",
                compiled_scene_dir=cdir,
                episode_meta={"episode_id": "ep1", "judge_success": True},
                rr_module=fake,
            )
            self.assertEqual(info["frames"], 5)
            self.assertEqual(info["bones_logged"], len(G1_29_INSPIRE_BONES))
            entities = {e for e, _, _ in fake.logs}
            self.assertIn("world", entities)
            self.assertIn("world/scene/surfaces", entities)
            self.assertIn("world/scene/fullmesh_colliders", entities)
            self.assertIn("world/robot/skeleton_29dof_inspire5f", entities)
            self.assertIn("world/objects/live_interactive_objects", entities)
            self.assertIn("telemetry/object_lift_cm", entities)
            self.assertIn("telemetry/inspire_finger_aperture_cm", entities)
            self.assertIn("telemetry/joints/waist_pitch_joint", entities)
            self.assertIn("flywheel/episode_summary", entities)

            obj_labels = [
                p[1]["labels"][0]
                for e, p, _ in fake.logs
                if e == "world/objects/live_interactive_objects"
            ]
            self.assertTrue(any("TRUE_CONTACT_HELD" in lbl for lbl in obj_labels))

    def test_export_flywheel_run_creates_episode_and_combined_rrds(self) -> None:
        fake = _FakeRR()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz1 = root / "trajs" / "ep1.npz"
            npz2 = root / "trajs" / "ep2.npz"
            npz1.parent.mkdir(parents=True)
            _make_sample_npz(npz1, "am134_38_paper_bag_001")
            _make_sample_npz(npz2, "am134_21_books_08")
            (root / "flywheel_closed_loop_report.json").write_text(
                json.dumps(
                    {
                        "episodes_total": 2,
                        "clean_episodes_exported": 2,
                        "total_frames_exported": 10,
                        "episodes": [
                            {"episode_id": "ep1", "object_id": "am134_38_paper_bag_001", "traj_npz": str(npz1), "pure_physics_lift_cm": 12.5, "hand_contacts": 4, "contact_force_n": 30.8, "s2_mode": "local_vllm"},
                            {"episode_id": "ep2", "object_id": "am134_21_books_08", "traj_npz": str(npz2), "pure_physics_lift_cm": 14.9, "hand_contacts": 7, "contact_force_n": 39.1, "s2_mode": "scripted"},
                        ],
                        "s1_training_report": {"policy_family": "act_pytorch_cuda", "loss_reduction_pct": 99.89, "hot_reloaded": True},
                    }
                ),
                encoding="utf-8",
            )
            manifest = export_flywheel_run_to_rerun(root, rr_module=fake)
            self.assertEqual(len(manifest["episode_rrds"]), 2)
            self.assertEqual(manifest["combined_rrd"]["total_frames"], 10)
            self.assertTrue(Path(manifest["manifest_path"]).exists())
            self.assertTrue(Path(manifest["combined_rrd"]["rrd_path"]).exists())


if __name__ == "__main__":
    unittest.main()
