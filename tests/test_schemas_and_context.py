"""Unit tests for Pose6D, PrimitiveTrace, and >3-step image pruning window."""

from __future__ import annotations

import unittest

import numpy as np

from roboticx_sim_harness.core.schemas import (
    ErrorCode,
    ExecutionStatus,
    Pose6D,
    PrimitiveTrace,
    TraceHistoryWindow,
)


class TestSchemasAndContext(unittest.TestCase):
    def test_pose6d_matrix_roundtrip(self) -> None:
        pose = Pose6D(x=0.31, y=-0.14, z=0.22, roll=0.15, pitch=-0.25, yaw=0.6)
        T = pose.to_matrix()
        self.assertEqual(T.shape, (4, 4))
        self.assertTrue(np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6))
        recovered = Pose6D.from_matrix(T)
        self.assertAlmostEqual(recovered.x, pose.x, places=6)
        self.assertAlmostEqual(recovered.y, pose.y, places=6)
        self.assertAlmostEqual(recovered.z, pose.z, places=6)
        self.assertAlmostEqual(recovered.roll, pose.roll, places=6)
        self.assertAlmostEqual(recovered.pitch, pose.pitch, places=6)
        self.assertAlmostEqual(recovered.yaw, pose.yaw, places=6)

    def test_trace_history_window_prunes_older_images(self) -> None:
        window = TraceHistoryWindow(max_image_steps=3)
        for i in range(5):
            window.append(
                PrimitiveTrace(
                    step_index=i + 1,
                    primitive_name="locate_object_3d",
                    status=ExecutionStatus.SUCCESS,
                    error_code=ErrorCode.NONE,
                    images={"head_rgbd": f"b64_head_{i+1}", "left_wrist_rgbd": f"b64_lw_{i+1}"},
                )
            )
        ctx = window.to_llm_context()
        self.assertEqual(len(ctx), 5)
        for idx in range(2):
            self.assertEqual(ctx[idx]["images"], {})
            self.assertTrue(ctx[idx]["images_pruned"])
        for idx in range(2, 5):
            self.assertIn("head_rgbd", ctx[idx]["images"])
            self.assertFalse(ctx[idx]["images_pruned"])


if __name__ == "__main__":
    unittest.main()
