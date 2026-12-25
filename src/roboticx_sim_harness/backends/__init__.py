"""Layer 1 backends: DDS bridge, Inspire hand, Genesis, MuJoCo sim/sandbox, Isaac Lab, factory."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AlignmentReport",
    "DexGraspV7PickLiftSkill",
    "DynamicObjectAsset",
    "GenesisInteractiveSimEnv",
    "INSPIRE_FINGER_NAMES",
    "InspireHandDriver",
    "MuJoCoInteractiveSimEnv",
    "OmniNSMv641DoFSkill",
    "OmniNSMv7S0Controller",
    "PhysicalAndVLMTaskJudge",
    "RealG1PreflightReport",
    "RealUnitreeSDK2Transport",
    "SceneAssetBundle",
    "StaticCollisionBox",
    "TrueContactInspireSceneRunner",
    "build_harness_from_config",
    "bundle_to_planning_scene",
    "compile_merged_mujoco_scene_mjcf",
    "compile_static_collision_mjcf",
    "compute_genesis_camera_pose",
    "load_scene_asset_bundle",
    "load_scene_config",
    "run_real_g1_preflight",
    "validate_visual_collision_alignment",
]


def __getattr__(name: str) -> Any:
    if name in ("RealG1PreflightReport", "build_harness_from_config", "run_real_g1_preflight"):
        from roboticx_sim_harness.backends import factory

        return getattr(factory, name)
    if name in ("INSPIRE_FINGER_NAMES", "InspireHandDriver"):
        from roboticx_sim_harness.backends import inspire_hand

        return getattr(inspire_hand, name)
    if name in ("GenesisInteractiveSimEnv", "compute_genesis_camera_pose"):
        from roboticx_sim_harness.backends import genesis_sim_env

        return getattr(genesis_sim_env, name)
    if name in ("MuJoCoInteractiveSimEnv", "PhysicalAndVLMTaskJudge"):
        from roboticx_sim_harness.backends import mujoco_sim_env

        return getattr(mujoco_sim_env, name)
    if name in (
        "DexGraspV7PickLiftSkill",
        "OmniNSMv641DoFSkill",
        "OmniNSMv7S0Controller",
        "TrueContactInspireSceneRunner",
    ):
        from roboticx_sim_harness.backends import omni_nsm_cerebellum

        return getattr(omni_nsm_cerebellum, name)
    if name == "RealUnitreeSDK2Transport":
        from roboticx_sim_harness.backends import dds_bridge

        return getattr(dds_bridge, name)
    if name in (
        "AlignmentReport",
        "DynamicObjectAsset",
        "SceneAssetBundle",
        "StaticCollisionBox",
        "bundle_to_planning_scene",
        "compile_merged_mujoco_scene_mjcf",
        "compile_static_collision_mjcf",
        "load_scene_asset_bundle",
        "load_scene_config",
        "validate_visual_collision_alignment",
    ):
        from roboticx_sim_harness.backends import scene_asset_loader

        return getattr(scene_asset_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
