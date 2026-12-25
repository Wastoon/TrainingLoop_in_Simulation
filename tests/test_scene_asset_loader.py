"""Unit tests for decoupled PBR visual + compact rigid-box / CoACD dual-engine scene loader."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from roboticx_sim_harness.backends import (
    DynamicObjectAsset,
    GenesisInteractiveSimEnv,
    MuJoCoInteractiveSimEnv,
    SceneAssetBundle,
    StaticCollisionBox,
    bundle_to_planning_scene,
    compile_merged_mujoco_scene_mjcf,
    compile_static_collision_mjcf,
    load_scene_asset_bundle,
    load_scene_config,
    validate_visual_collision_alignment,
)
from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox
from roboticx_sim_harness.backends.scene_asset_loader import (
    euler_deg_to_quat_wxyz,
    load_compiled_collision_boxes,
    load_pbr_glb_manifest,
)
from roboticx_sim_harness.config import get_repo_root
from roboticx_sim_harness.core.g1_specs import UPPER_BODY_JOINT_NAMES
from roboticx_sim_harness.core.schemas import ErrorCode
from roboticx_sim_harness.planning.voxel_planner import BoxObstacle, ESDFGrid


def _make_fake_genesis_module():
    """Create a minimal fake genesis module recording morph/scene calls for Genesis 1.2.3 parity."""
    recorded = {
        "morphs": [],
        "entities": [],
        "renderer": None,
        "built": False,
    }

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class FakeJoint:
        def __init__(self, idx):
            self.dofs_idx_local = [idx]

    class FakeLink:
        def __init__(self, idx):
            self.idx_local = idx

        def get_pos(self):
            return FakeTensor([0.0, 0.0, 0.79])

        def get_quat(self):
            return FakeTensor([1.0, 0.0, 0.0, 0.0])

    class FakeEntity:
        def __init__(self, morph, idx):
            self.morph = morph
            self._idx = idx
            self._pos = np.asarray(getattr(morph, "pos", (0.0, 0.0, 0.85)), dtype=np.float32)
            self._quat = np.asarray(getattr(morph, "quat", (1.0, 0.0, 0.0, 0.0)), dtype=np.float32)

        def get_joint(self, name):
            raise KeyError(name)

        def get_link(self, name):
            return FakeLink(0)

        def get_pos(self):
            return FakeTensor(self._pos)

        def get_quat(self):
            return FakeTensor(self._quat)

        def set_dofs_kp(self, *args, **kwargs):
            pass

        def set_dofs_kv(self, *args, **kwargs):
            pass

        def set_dofs_force_range(self, *args, **kwargs):
            pass

        def set_dofs_position(self, *args, **kwargs):
            pass

        def control_dofs_position(self, *args, **kwargs):
            pass

    class FakeCamera:
        def set_pose(self, **kwargs):
            pass

        def render(self, rgb=True, depth=True, segmentation=False, antialiasing=False):
            return (
                np.zeros((120, 160, 3), dtype=np.uint8),
                np.ones((120, 160), dtype=np.float32),
                None,
                None,
            )

    class FakeMorph:
        def __init__(self, kind, **kwargs):
            self.kind = kind
            self.kwargs = kwargs
            for k, v in kwargs.items():
                setattr(self, k, v)

    class FakeCoacdOptions:
        def __init__(self, threshold=0.05):
            self.threshold = threshold

    class FakeScene:
        def __init__(self, **kwargs):
            recorded["renderer"] = kwargs.get("renderer")

        def add_entity(self, morph):
            recorded["morphs"].append(morph)
            ent = FakeEntity(morph, len(recorded["entities"]))
            recorded["entities"].append(ent)
            return ent

        def add_camera(self, **kwargs):
            return FakeCamera()

        def build(self, **kwargs):
            recorded["built"] = True

        def step(self):
            pass

        def reset(self):
            pass

    mod = types.ModuleType("genesis")
    mod.gpu = "gpu"
    mod.cpu = "cpu"
    mod._initialized = True
    mod.backend = "gpu"
    mod.init = lambda **kwargs: None
    mod.Scene = FakeScene
    mod.renderers = types.SimpleNamespace(
        Rasterizer=lambda **kwargs: ("rasterizer", kwargs),
        RayTracer=lambda **kwargs: ("raytracer", kwargs),
    )
    mod.surfaces = types.SimpleNamespace(
        Emission=lambda **kwargs: ("emission", kwargs),
    )
    mod.textures = types.SimpleNamespace(
        ImageTexture=lambda **kwargs: ("image_texture", kwargs),
    )
    mod.options = types.SimpleNamespace(
        SimOptions=lambda **kwargs: ("sim_options", kwargs),
        VisOptions=lambda **kwargs: ("vis_options", kwargs),
        CoacdOptions=FakeCoacdOptions,
    )
    mod.morphs = types.SimpleNamespace(
        MJCF=lambda **kwargs: FakeMorph("MJCF", **kwargs),
        Mesh=lambda **kwargs: FakeMorph("Mesh", **kwargs),
        Box=lambda **kwargs: FakeMorph("Box", **kwargs),
    )
    return mod, recorded


def _minimal_tetrahedron_stl_bytes() -> bytes:
    """Return a valid 284-byte binary STL tetrahedron with positive volume for MuJoCo decoding."""
    v0 = (0.0, 0.0, 0.0)
    v1 = (0.05, 0.0, 0.0)
    v2 = (0.0, 0.05, 0.0)
    v3 = (0.0, 0.0, 0.05)
    faces = [
        (v0, v2, v1),
        (v0, v1, v3),
        (v1, v2, v3),
        (v2, v0, v3),
    ]
    buf = bytearray(b"roboticx_sim_harness_test_stl".ljust(80, b"\x00"))
    buf += struct.pack("<I", len(faces))
    for a, b, c in faces:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        buf += struct.pack("<3f", nx / norm, ny / norm, nz / norm)
        buf += struct.pack("<3f", *a)
        buf += struct.pack("<3f", *b)
        buf += struct.pack("<3f", *c)
        buf += struct.pack("<H", 0)
    return bytes(buf)


def _create_mock_scene_dirs(tmp_path: Path):
    """Create realistic decoupled PBR GLB + compiled rigid-box directories."""
    pbr_dir = tmp_path / "pbr_glb" / "ai043_mock"
    objs_dir = pbr_dir / "objects"
    objs_dir.mkdir(parents=True)
    (pbr_dir / "scene_static_pbr.glb").write_bytes(b"GLB_STATIC")
    (objs_dir / "ceramic_bowl.glb").write_bytes(b"GLB_BOWL")
    (objs_dir / "kraft_bag.glb").write_bytes(b"GLB_BAG")
    (pbr_dir / "studio.hdr").write_bytes(b"HDR_DATA")

    manifest = {
        "scene_id": "ai043_mock",
        "display_name": "AI043 Mock Kitchen",
        "up_axis": "Y",
        "static_glb": "scene_static_pbr.glb",
        "hdri_path": "studio.hdr",
        "objects": {
            "ceramic_bowl": {
                "label": "ceramic bowl",
                "visual_glb": "objects/ceramic_bowl.glb",
                "pos": [0.45, 0.12, 0.90],
                "bbox_size": [0.14, 0.14, 0.08],
                "mass_kg": 0.35,
                "coacd_threshold": 0.04,
                "semantic_aliases": ["bowl", "陶瓷碗"],
            },
            "kraft_bag": {
                "label": "kraft paper bag",
                "glb": "objects/kraft_bag.glb",
                "position": [0.50, -0.15, 0.94],
                "extents": [0.16, 0.12, 0.22],
                "mass": 0.18,
            },
        },
    }
    (pbr_dir / "pbr_glb_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    comp_dir = tmp_path / "assets_compiled" / "ai043_mock_v2"
    stl_dir = comp_dir / "objects"
    stl_dir.mkdir(parents=True)
    (stl_dir / "ceramic_bowl.stl").write_bytes(_minimal_tetrahedron_stl_bytes())

    boxes = []
    # Box 0: AABB format (countertop positioned in front of robot)
    boxes.append(
        {
            "name": "kitchen_counter",
            "category": "countertop",
            "min": [0.35, -0.80, 0.0],
            "max": [0.95, 0.80, 0.86],
        }
    )
    # Box 1: center + half_extents + euler_deg format
    boxes.append(
        {
            "name": "side_wall_left",
            "center": [0.0, 1.8, 1.2],
            "half_extents": [2.0, 0.1, 1.2],
            "euler_deg": [0.0, 0.0, 0.0],
        }
    )
    # Boxes 2..114: full size format (total = 115 boxes like AI043)
    for i in range(2, 115):
        boxes.append(
            {
                "id": f"filler_box_{i:03d}",
                "pos": [2.5 + 0.05 * (i % 10), -1.5 + 0.1 * (i // 10), 0.5],
                "size": [0.04, 0.04, 0.10],
            }
        )

    esdf_path = comp_dir / "esdf.npz"
    xs = np.arange(-1.0, 2.0, 0.25)
    grid = np.ones((len(xs), len(xs), len(xs)), dtype=np.float32) * 0.5
    np.savez(str(esdf_path), origin=np.array([-1.0, -1.0, 0.0]), voxel_size=0.25, sdf=grid)

    compiled = {
        "scene_id": "ai043_mock",
        "robot_spawn": {"pos": [0.0, 0.0, 0.79], "yaw_deg": 0.0},
        "boxes": boxes,
    }
    (comp_dir / "compiled_scene.json").write_text(json.dumps(compiled), encoding="utf-8")
    return pbr_dir, comp_dir


class TestSceneAssetLoader(unittest.TestCase):
    def test_resilient_manifest_and_compiled_115_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pbr_dir, comp_dir = _create_mock_scene_dirs(Path(tmp))
            boxes, meta = load_compiled_collision_boxes(comp_dir)
            self.assertEqual(len(boxes), 115)
            self.assertTrue(boxes[0].is_support_surface)
            self.assertAlmostEqual(boxes[0].center_xyz[0], 0.65, places=5)
            self.assertAlmostEqual(boxes[0].half_extents_xyz[2], 0.43, places=5)
            self.assertAlmostEqual(boxes[2].half_extents_xyz[0], 0.02, places=5)
            self.assertIsNotNone(meta["esdf_path"])
            self.assertIn("ceramic_bowl", meta["object_stls"])

            pbr_meta = load_pbr_glb_manifest(pbr_dir)
            self.assertEqual(pbr_meta["static_visual_euler_deg"], (90.0, 0.0, 0.0))
            self.assertEqual(len(pbr_meta["dynamic_objects"]), 2)

            bundle = load_scene_asset_bundle(
                pbr_glb_dir=pbr_dir,
                compiled_scene_dir=comp_dir,
                allow_missing_files=False,
            )
            self.assertEqual(bundle.scene_id, "ai043_mock")
            self.assertEqual(len(bundle.static_boxes), 115)
            self.assertEqual(len(bundle.dynamic_objects), 2)
            bowl = next(o for o in bundle.dynamic_objects if o.object_id == "ceramic_bowl")
            self.assertIsNotNone(bowl.collision_mesh)
            self.assertTrue(bowl.collision_mesh.name.endswith("ceramic_bowl.stl"))
            self.assertEqual(bowl.coacd_threshold, 0.04)

    def test_compile_static_and_merged_mjcf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pbr_dir, comp_dir = _create_mock_scene_dirs(tmp_path)
            bundle = load_scene_asset_bundle(pbr_dir, comp_dir, allow_missing_files=False)

            static_xml_path = tmp_path / "static_col.xml"
            static_xml = compile_static_collision_mjcf(bundle, output_path=static_xml_path)
            root = ET.fromstring(static_xml)
            static_body = root.find("./worldbody/body[@name='scene_static_colliders']")
            self.assertIsNotNone(static_body)
            self.assertIsNone(static_body.find("freejoint"))
            geoms = static_body.findall("geom")
            self.assertEqual(len(geoms), 115)

            robot_mjcf = get_repo_root() / "assets/g1_29dof/mjcf/g1_29dof_minimal.xml"
            bundle.robot_spawn_xyz = (0.1, -0.2, 0.80)
            bundle.robot_spawn_yaw_rad = 0.5
            merged_xml = compile_merged_mujoco_scene_mjcf(
                robot_mjcf_path=robot_mjcf,
                bundle=bundle,
                output_path=tmp_path / "merged.xml",
            )
            mroot = ET.fromstring(merged_xml)
            pelvis = mroot.find("./worldbody/body[@name='pelvis']")
            self.assertIsNotNone(pelvis)
            self.assertTrue(pelvis.get("pos", "").startswith("0.100000 -0.200000 0.800000"))
            dyn_bowl = mroot.find("./worldbody/body[@name='scene_dyn_ceramic_bowl']")
            self.assertIsNotNone(dyn_bowl)
            self.assertIsNotNone(dyn_bowl.find("freejoint"))
            # Bowl has STL -> mesh geom; bag has no STL -> box proxy
            self.assertEqual(dyn_bowl.find("geom").get("type"), "mesh")
            dyn_bag = mroot.find("./worldbody/body[@name='scene_dyn_kraft_bag']")
            self.assertIsNotNone(dyn_bag)
            self.assertEqual(dyn_bag.find("geom").get("type"), "box")

    def test_alignment_validation_catches_errors(self) -> None:
        bad_bundle = SceneAssetBundle(
            scene_id="bad",
            static_visual_glb=Path("/nonexistent/room.glb"),
            robot_spawn_xyz=(0.0, 0.0, 0.79),
            static_boxes=[
                # Inside robot spawn
                StaticCollisionBox(
                    name="spawn_blocker",
                    center_xyz=(0.0, 0.0, 0.79),
                    half_extents_xyz=(0.2, 0.2, 0.2),
                ),
                # Centimeter-scale mistake (80 m tall)
                StaticCollisionBox(
                    name="huge_cm_box",
                    center_xyz=(10.0, 0.0, 40.0),
                    half_extents_xyz=(10.0, 10.0, 40.0),
                ),
            ],
        )
        rep = validate_visual_collision_alignment(bad_bundle, require_files_exist=True)
        self.assertFalse(rep.passed)
        self.assertFalse(rep.checks["files_exist"])
        self.assertFalse(rep.checks["metric_scale_sane"])
        self.assertFalse(rep.checks["robot_spawn_clear"])

    def test_oriented_box_esdf_and_sandbox_scene_collision(self) -> None:
        # Oriented box rotated 45 deg about Z
        q45 = euler_deg_to_quat_wxyz((0.0, 0.0, 45.0))
        obox = BoxObstacle(
            name="rot_box",
            center_xyz=(0.0, 0.0, 0.0),
            half_extents_xyz=(1.0, 0.1, 0.5),
            quat_wxyz=q45,
        )
        # Point along the rotated X axis at r=0.8 should be strictly inside
        p_in = np.array([0.8 * math.cos(math.pi / 4), 0.8 * math.sin(math.pi / 4), 0.0])
        self.assertLess(obox.distance_to_point(p_in), 0.0)
        # Point perpendicular to rotated X axis at r=0.5 should be outside
        p_out = np.array([-0.5 * math.sin(math.pi / 4), 0.5 * math.cos(math.pi / 4), 0.0])
        self.assertGreater(obox.distance_to_point(p_out), 0.3)

        # ESDF grid query
        with tempfile.TemporaryDirectory() as tmp:
            esdf_file = Path(tmp) / "esdf.npz"
            sdf = np.full((4, 4, 4), 0.42, dtype=np.float32)
            np.savez(str(esdf_file), origin=np.array([0.0, 0.0, 0.0]), voxel_size=0.5, sdf=sdf)
            grid = ESDFGrid.from_npz(esdf_file)
            self.assertAlmostEqual(grid.distance_to_point(np.array([0.5, 0.5, 0.5])), 0.42, places=4)

        # Bundle blocking right arm reaching straight forward into wall box
        blocking_bundle = SceneAssetBundle(
            scene_id="wall_test",
            robot_spawn_xyz=(0.0, 0.0, 0.79),
            static_boxes=[
                StaticCollisionBox(
                    name="front_counter",
                    center_xyz=(0.25, -0.15, 0.88),
                    half_extents_xyz=(0.12, 0.30, 0.25),
                )
            ],
        )
        scene = bundle_to_planning_scene(blocking_bundle)
        self.assertEqual(len(scene.boxes), 1)
        sandbox = MuJoCoDryRunSandbox(scene_bundle=blocking_bundle, prefer_mujoco=False)
        q_reach = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
        q_reach["right_shoulder_pitch_joint"] = -1.2
        q_reach["right_elbow_joint"] = 0.8
        diag_blocked = sandbox.dry_run_waypoints([q_reach])
        self.assertFalse(diag_blocked.passed)
        self.assertEqual(diag_blocked.error_code, ErrorCode.SCENE_COLLISION)
        self.assertTrue(diag_blocked.scene_collision_detected)

        # Clear bundle should pass zero pose
        clear_bundle = SceneAssetBundle(
            scene_id="clear_test",
            robot_spawn_xyz=(0.0, 0.0, 0.79),
            static_boxes=[
                StaticCollisionBox(
                    name="far_wall",
                    center_xyz=(2.0, 0.0, 1.0),
                    half_extents_xyz=(0.1, 1.0, 1.0),
                )
            ],
        )
        sandbox_clear = MuJoCoDryRunSandbox(scene_bundle=clear_bundle, prefer_mujoco=False)
        q_zero = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
        diag_ok = sandbox_clear.dry_run_waypoints([q_zero])
        self.assertTrue(diag_ok.passed, msg=diag_ok.message)
        sandbox.close()
        sandbox_clear.close()

    def test_genesis_live_mock_decoupled_loading_calls(self) -> None:
        fake_gs, recorded = _make_fake_genesis_module()
        with tempfile.TemporaryDirectory() as tmp:
            pbr_dir, comp_dir = _create_mock_scene_dirs(Path(tmp))
            bundle = load_scene_asset_bundle(pbr_dir, comp_dir, allow_missing_files=False)
            with mock.patch.dict(sys.modules, {"genesis": fake_gs}):
                env = GenesisInteractiveSimEnv(
                    scene_bundle=bundle,
                    renderer="raytracer",
                    show_collision_overlay=False,
                    prefer_genesis=True,
                )
                self.assertTrue(env.is_live)
                self.assertTrue(recorded["built"])
                self.assertEqual(recorded["renderer"][0], "raytracer")
                self.assertIn("env_surface", recorded["renderer"][1])

                morphs = recorded["morphs"]
                # 1 robot MJCF + 1 static GLB + 1 static collision MJCF + 2 dynamic GLBs
                self.assertEqual(len(morphs), 5)

                robot_m, static_vis_m, static_col_m, dyn0_m, dyn1_m = morphs
                self.assertEqual(robot_m.kind, "MJCF")
                self.assertEqual(static_vis_m.kind, "Mesh")
                self.assertTrue(static_vis_m.kwargs["fixed"])
                self.assertFalse(static_vis_m.kwargs["collision"])
                self.assertFalse(static_vis_m.kwargs["convexify"])
                self.assertEqual(static_vis_m.kwargs["euler"], (90.0, 0.0, 0.0))

                self.assertEqual(static_col_m.kind, "MJCF")
                self.assertTrue(static_col_m.kwargs["collision"])
                self.assertFalse(static_col_m.kwargs["visualization"])

                for dyn_m in (dyn0_m, dyn1_m):
                    self.assertEqual(dyn_m.kind, "Mesh")
                    self.assertFalse(dyn_m.kwargs["fixed"])
                    self.assertTrue(dyn_m.kwargs["convexify"])
                    self.assertIn("coacd_options", dyn_m.kwargs)

                qc = env.run_physics_settle_qc(steps=5, max_drift_m=0.05)
                self.assertTrue(qc["passed"])
                self.assertEqual(len(qc["per_object_drift_m"]), 2)
                env.close()

    def test_genesis_and_mujoco_fallback_parity_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pbr_dir, comp_dir = _create_mock_scene_dirs(tmp_path)
            bundle = load_scene_asset_bundle(pbr_dir, comp_dir, allow_missing_files=False)

            env_g = GenesisInteractiveSimEnv(scene_bundle=bundle, prefer_genesis=False, render_width=160, render_height=120)
            env_m = MuJoCoInteractiveSimEnv(scene_bundle=bundle, prefer_mujoco=False, render_width=160, render_height=120)
            q_zero = {n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
            fg = env_g.capture_frame("head_rgbd", q_zero)
            fm = env_m.capture_frame("head_rgbd", q_zero)
            self.assertEqual(fg.rgb.shape, fm.rgb.shape)
            self.assertEqual(set(env_g.get_dynamic_object_poses().keys()), set(env_m.get_dynamic_object_poses().keys()))
            self.assertIn("ceramic_bowl_lifted_m", env_g.get_physical_deltas())
            self.assertIn("ceramic_bowl_lifted_m", env_m.get_physical_deltas())
            env_g.close()
            env_m.close()

            scene_yaml = tmp_path / "ai043_mock.yaml"
            scene_yaml.write_text(
                "\n".join(
                    [
                        "scene_id: ai043_mock",
                        'display_name: "AI043 Mock"',
                        f'pbr_glb_dir: "{pbr_dir}"',
                        f'compiled_scene_dir: "{comp_dir}"',
                        "use_static_collision_boxes: true",
                        "robot_spawn_xyz: [0.0, 0.0, 0.79]",
                        "robot_spawn_yaw_rad: 0.0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            repo_root = get_repo_root()
            proc_v = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts/verify_scene_bundle.py"),
                    "--scene",
                    str(scene_yaml),
                    "--output-dir",
                    str(tmp_path / "out_verify"),
                    "--run-mujoco",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_v.returncode, 0, msg=proc_v.stderr)
            v_out = json.loads(proc_v.stdout)
            self.assertTrue(v_out["alignment"]["passed"])
            self.assertEqual(v_out["alignment"]["static_box_count"], 115)
            self.assertIn("static_collision_mjcf", v_out["compiled_outputs"])
            self.assertIn("mujoco_check", v_out)

            proc_nl = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts/run_nl_task.py"),
                    "--task",
                    "Inspect ceramic bowl",
                    "--scene",
                    str(scene_yaml),
                    "--s2-backend",
                    "scripted",
                    "--sim-backend",
                    "genesis",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_nl.returncode, 0, msg=proc_nl.stderr)
            nl_out = json.loads(proc_nl.stdout)
            self.assertEqual(nl_out["scene"], "ai043_mock")
            self.assertTrue(nl_out["sim_env_backend"].startswith("genesis_"))

    def test_load_preset_scene_configs(self) -> None:
        kitchen = load_scene_config("ai043_kitchen", allow_missing_files=True)
        self.assertEqual(kitchen.scene_id, "ai043_kitchen")
        self.assertTrue(str(kitchen.static_visual_glb).endswith("ai043_kitchen/scene_static_pbr.glb"))

        studio = load_scene_config("usd_3fo4_studio", allow_missing_files=True)
        self.assertEqual(studio.scene_id, "usd_3fo4_studio")
        self.assertTrue(str(studio.static_visual_glb).endswith("usd_studio_hydrated_pbr/scene_static_pbr.glb"))
        self.assertTrue(str(studio.hdri_path).endswith(".hdr"))

    def test_real_ai043_v2_schema_esdf_dict_voxel_colliders_center_m(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pbr_dir = root / "pbr"
            (pbr_dir / "objects").mkdir(parents=True)
            (pbr_dir / "scene_static_pbr.glb").write_bytes(b"GLB")
            (pbr_dir / "objects" / "moka.glb").write_bytes(b"GLB_OBJ")
            (pbr_dir / "pbr_glb_manifest.json").write_text(
                json.dumps(
                    {
                        "static_glb": "scene_static_pbr.glb",
                        "interactive_objects": [
                            {
                                "id": "moka",
                                "glb": "objects/moka.glb",
                                "center_m": [-0.747, 3.305, 0.968],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            comp_dir = root / "compiled"
            comp_dir.mkdir()
            (comp_dir / "esdf_2d.npz").write_bytes(b"NPZ")
            (comp_dir / "compiled_scene.json").write_text(
                json.dumps(
                    {
                        "schema_version": "universal_scene_v2_fullmesh",
                        "esdf": {"file": "esdf_2d.npz", "res_m": 0.05},
                        "voxel_colliders": [
                            {"center": [-0.78, 3.60, 0.85], "half_size": [1.85, 0.10, 0.85], "tier": 3}
                        ],
                        "interactive_objects": [
                            {
                                "id": "moka",
                                "category": "Bowl",
                                "center": [-0.747, 3.305, 0.968],
                                "size_m": [0.137, 0.145, 0.150],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bundle = load_scene_asset_bundle(pbr_dir, comp_dir, allow_missing_files=False)
            self.assertEqual(len(bundle.static_boxes), 1)
            self.assertEqual(bundle.esdf_path, comp_dir / "esdf_2d.npz")
            self.assertEqual(len(bundle.dynamic_objects), 1)
            moka = bundle.dynamic_objects[0]
            self.assertAlmostEqual(moka.pose_xyz[0], -0.747, places=3)
            self.assertAlmostEqual(moka.pose_xyz[1], 3.305, places=3)
            self.assertAlmostEqual(moka.bbox_size_xyz[2], 0.150, places=3)
            self.assertEqual(moka.category, "Bowl")


if __name__ == "__main__":
    unittest.main()
