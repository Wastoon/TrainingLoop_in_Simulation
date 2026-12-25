#!/usr/bin/env python3
"""Patch a G1 29-DOF Isaac Lab USD with head & wrist RGB-D cameras (or export dry-run manifest)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Union

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics
from roboticx_sim_harness.core.schemas import CameraExtrinsics


def _usd_camera_manifest_dict(cameras: list) -> Dict[str, Any]:
    entries = []
    for cam in cameras:
        # USD camera aperture calculation from vertical FOV
        vertical_aperture_mm = 20.955
        horizontal_aperture_mm = vertical_aperture_mm * (cam.width / cam.height)
        focal_length_mm = (vertical_aperture_mm / 2.0) / math.tan(
            math.radians(cam.fov_y_deg) / 2.0
        )
        entries.append(
            {
                "name": cam.name,
                "parent_link": cam.parent_link,
                "prim_path_suffix": f"{cam.parent_link}/{cam.name}",
                "position_xyz": list(cam.position_xyz),
                "quaternion_wxyz_opengl": list(cam.quaternion_wxyz_opengl),
                "fov_y_deg": cam.fov_y_deg,
                "width": cam.width,
                "height": cam.height,
                "fx": cam.fx,
                "fy": cam.fy,
                "cx": cam.cx,
                "cy": cam.cy,
                "usd_optics": {
                    "focal_length_mm": round(focal_length_mm, 4),
                    "vertical_aperture_mm": round(vertical_aperture_mm, 4),
                    "horizontal_aperture_mm": round(horizontal_aperture_mm, 4),
                },
            }
        )
    return {
        "schema_version": "1.0",
        "target_format": "usd_geom_camera",
        "convention": "opengl_camera_minus_z_forward_plus_y_up",
        "cameras": entries,
    }


def patch_usd_with_cameras(
    usd_in: Union[str, Path],
    extrinsics_json: Union[str, Path],
    usd_out: Union[str, Path],
    dry_run: bool = False,
) -> Dict[str, CameraExtrinsics]:
    """Attach ``UsdGeom.Camera`` prims under parent links, or write manifest JSON in ``dry_run``."""
    cameras = load_camera_extrinsics(extrinsics_json)
    out_path = Path(usd_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        manifest = _usd_camera_manifest_dict(cameras)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {cam.name: cam for cam in cameras}

    try:
        from pxr import Gf, Usd, UsdGeom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "pxr (Isaac Sim USD Python bindings) is not installed on this machine. "
            "Run on the remote Isaac Lab GPU DevBox or pass --dry-run to generate a manifest."
        ) from exc

    stage = Usd.Stage.Open(str(usd_in))
    if stage is None:
        raise FileNotFoundError(f"Unable to open USD stage: {usd_in}")

    prim_by_name = {prim.GetName(): prim for prim in stage.Traverse()}
    manifest = _usd_camera_manifest_dict(cameras)

    for cam, entry in zip(cameras, manifest["cameras"]):
        parent_prim = prim_by_name.get(cam.parent_link)
        if parent_prim is None:
            raise ValueError(
                f"Parent prim {cam.parent_link!r} for camera {cam.name!r} not found in {usd_in}."
            )
        cam_path = parent_prim.GetPath().AppendChild(cam.name)
        usd_cam = UsdGeom.Camera.Define(stage, cam_path)
        optics = entry["usd_optics"]
        usd_cam.CreateFocalLengthAttr(optics["focal_length_mm"])
        usd_cam.CreateVerticalApertureAttr(optics["vertical_aperture_mm"])
        usd_cam.CreateHorizontalApertureAttr(optics["horizontal_aperture_mm"])

        xform = UsdGeom.Xformable(usd_cam.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*cam.position_xyz))
        w, x, y, z = cam.quaternion_wxyz_opengl
        xform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))

    stage.GetRootLayer().Export(str(out_path))
    return {cam.name: cam for cam in cameras}


def read_cameras_from_usd_manifest(
    manifest_path: Union[str, Path],
) -> Dict[str, CameraExtrinsics]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cams: Dict[str, CameraExtrinsics] = {}
    for entry in data.get("cameras", []):
        cams[entry["name"]] = CameraExtrinsics(
            name=entry["name"],
            parent_link=entry["parent_link"],
            position_xyz=tuple(entry["position_xyz"]),
            quaternion_wxyz_opengl=tuple(entry["quaternion_wxyz_opengl"]),
            fov_y_deg=entry["fov_y_deg"],
            width=entry["width"],
            height=entry["height"],
            fx=entry["fx"],
            fy=entry["fy"],
            cx=entry["cx"],
            cy=entry["cy"],
        )
    return cams


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd-in", default="", help="Input USD path (optional in --dry-run)")
    parser.add_argument(
        "--extrinsics",
        default="assets/g1_29dof/cameras/wrist_cameras_extrinsics.json",
        help="Camera extrinsics SSOT JSON path",
    )
    parser.add_argument("--usd-out", required=True, help="Output USD or manifest JSON path")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write USD camera transform manifest JSON without requiring pxr",
    )
    args = parser.parse_args()
    if not args.dry_run and not args.usd_in:
        parser.error("--usd-in is required when not using --dry-run.")
    patched = patch_usd_with_cameras(
        args.usd_in, args.extrinsics, args.usd_out, dry_run=args.dry_run
    )
    mode = "manifest" if args.dry_run else "USD"
    print(f"Wrote {len(patched)} cameras ({mode}) to {args.usd_out}: {sorted(patched)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
