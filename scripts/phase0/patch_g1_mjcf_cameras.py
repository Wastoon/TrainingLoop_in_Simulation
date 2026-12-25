#!/usr/bin/env python3
"""Idempotently patch a G1 29-DOF MuJoCo MJCF with head & wrist RGB-D cameras."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Union
import xml.etree.ElementTree as ET

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics
from roboticx_sim_harness.core.schemas import CameraExtrinsics


def _format_floats(values: tuple) -> str:
    return " ".join(f"{float(v):.6f}" for v in values)


def patch_mjcf_with_cameras(
    mjcf_in: Union[str, Path],
    extrinsics_json: Union[str, Path],
    mjcf_out: Union[str, Path],
) -> Dict[str, CameraExtrinsics]:
    """Insert or update ``<camera>`` elements inside matching ``<body>`` tags."""
    cameras = load_camera_extrinsics(extrinsics_json)
    tree = ET.parse(str(mjcf_in))
    root = tree.getroot()

    body_by_name: Dict[str, ET.Element] = {}
    for body in root.iter("body"):
        name = body.attrib.get("name")
        if name:
            body_by_name[name] = body

    patched: Dict[str, CameraExtrinsics] = {}
    for cam in cameras:
        parent = body_by_name.get(cam.parent_link)
        if parent is None:
            raise ValueError(
                f"Parent body {cam.parent_link!r} for camera {cam.name!r} not found in {mjcf_in}."
            )

        existing = None
        for child in list(parent):
            if child.tag == "camera" and child.attrib.get("name") == cam.name:
                existing = child
                break
        if existing is None:
            existing = ET.SubElement(parent, "camera")

        existing.set("name", cam.name)
        existing.set("pos", _format_floats(cam.position_xyz))
        existing.set("quat", _format_floats(cam.quaternion_wxyz_opengl))
        existing.set("fovy", f"{cam.fov_y_deg:.3f}")
        existing.set("resolution", f"{cam.width} {cam.height}")
        patched[cam.name] = cam

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")

    out_path = Path(mjcf_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_path), encoding="utf-8", xml_declaration=False)
    return patched


def read_cameras_from_mjcf(
    mjcf_path: Union[str, Path], extrinsics_ref: Union[str, Path]
) -> Dict[str, CameraExtrinsics]:
    """Parse patched ``<camera>`` tags back from MJCF for alignment verification."""
    ref_by_name = {c.name: c for c in load_camera_extrinsics(extrinsics_ref)}
    tree = ET.parse(str(mjcf_path))
    root = tree.getroot()
    found: Dict[str, CameraExtrinsics] = {}

    for body in root.iter("body"):
        body_name = body.attrib.get("name", "")
        for child in body:
            if child.tag != "camera":
                continue
            name = child.attrib.get("name", "")
            if name not in ref_by_name:
                continue
            ref = ref_by_name[name]
            pos = tuple(float(v) for v in child.attrib["pos"].split())
            quat = tuple(float(v) for v in child.attrib["quat"].split())
            fovy = float(child.attrib["fovy"])
            res = child.attrib.get("resolution", f"{ref.width} {ref.height}").split()
            found[name] = CameraExtrinsics(
                name=name,
                parent_link=body_name,
                position_xyz=(pos[0], pos[1], pos[2]),
                quaternion_wxyz_opengl=(quat[0], quat[1], quat[2], quat[3]),
                fov_y_deg=fovy,
                width=int(res[0]),
                height=int(res[1]),
                fx=ref.fx,
                fy=ref.fy,
                cx=ref.cx,
                cy=ref.cy,
            )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf-in", required=True, help="Input MJCF XML path")
    parser.add_argument(
        "--extrinsics",
        default="assets/g1_29dof/cameras/wrist_cameras_extrinsics.json",
        help="Camera extrinsics SSOT JSON path",
    )
    parser.add_argument("--mjcf-out", required=True, help="Output patched MJCF XML path")
    args = parser.parse_args()
    patched = patch_mjcf_with_cameras(args.mjcf_in, args.extrinsics, args.mjcf_out)
    print(f"Patched {len(patched)} cameras into {args.mjcf_out}: {sorted(patched)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
