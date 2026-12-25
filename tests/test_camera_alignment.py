"""Unit tests for dual-sim camera patching and < 1.5 cm reprojection alignment."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "phase0"))

from patch_g1_mjcf_cameras import patch_mjcf_with_cameras, read_cameras_from_mjcf  # noqa: E402
from patch_g1_usd_cameras import patch_usd_with_cameras, read_cameras_from_usd_manifest  # noqa: E402
from roboticx_sim_harness.backends.camera_alignment import (  # noqa: E402
    compute_dual_sim_reprojection_error_cm,
)
from roboticx_sim_harness.backends.isaaclab_bridge import IsaacLabSimBridge  # noqa: E402


class TestCameraAlignment(unittest.TestCase):
    def test_mjcf_and_usd_patch_idempotent_and_aligned(self) -> None:
        extrinsics = REPO_ROOT / "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
        mjcf_in = REPO_ROOT / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"

        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_out = Path(tmpdir) / "g1.patched.xml"
            usd_manifest = Path(tmpdir) / "g1.manifest.json"

            # Patch twice to confirm idempotency
            patch_mjcf_with_cameras(mjcf_in, extrinsics, mjcf_out)
            patch_mjcf_with_cameras(mjcf_in, extrinsics, mjcf_out)
            xml_text = mjcf_out.read_text(encoding="utf-8")
            self.assertEqual(xml_text.count('name="head_rgbd"'), 1)
            self.assertEqual(xml_text.count('name="left_wrist_rgbd"'), 1)
            self.assertEqual(xml_text.count('name="right_wrist_rgbd"'), 1)

            patch_usd_with_cameras("", extrinsics, usd_manifest, dry_run=True)

            mj_cams = read_cameras_from_mjcf(mjcf_out, extrinsics)
            usd_cams = read_cameras_from_usd_manifest(usd_manifest)
            result = compute_dual_sim_reprojection_error_cm(mj_cams, usd_cams)
            self.assertTrue(result["passed"], msg=str(result))
            self.assertLess(result["max_error_cm"], 1.5)

    def test_isaaclab_camera_contract(self) -> None:
        contract = IsaacLabSimBridge().validate_camera_contract()
        self.assertEqual(
            sorted(contract["cameras_found"]),
            ["head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"],
        )


if __name__ == "__main__":
    unittest.main()
