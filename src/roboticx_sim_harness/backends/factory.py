"""Config-driven backend factory and real_g1 migration preflight validator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics
from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.backends.mujoco_sandbox import MuJoCoDryRunSandbox
from roboticx_sim_harness.config import HarnessConfig, get_repo_root, load_harness_config
from roboticx_sim_harness.core.g1_specs import ARM_SDK_WEIGHT_INDEX
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.perception_stub import PerceptionProvider
from roboticx_sim_harness.core.skill_library import SkillLibrary
from roboticx_sim_harness.mcp_server import G1MCPGateway


class RealG1PreflightReport(BaseModel):
    """Config-only sim-to-real switch readiness report."""

    passed: bool
    checks: Dict[str, bool] = Field(default_factory=dict)
    dds_topics_aligned: bool = False
    s0_wbc_locked: bool = False
    camera_extrinsics_aligned: bool = False
    real_g1_mode_routed: bool = False
    arm_sdk_weight_index: int = ARM_SDK_WEIGHT_INDEX
    messages: List[str] = Field(default_factory=list)


def _resolve_repo_path(path_str: Optional[str]) -> Optional[Path]:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (get_repo_root() / p)


def build_harness_from_config(
    config: HarnessConfig,
    skill_library: Optional[SkillLibrary] = None,
    perception_provider: Optional[PerceptionProvider] = None,
) -> Tuple[G1HarnessAPI, G1MCPGateway]:
    """Instantiate Layer 1–3 stack strictly from YAML ``HarnessConfig`` (no code edits to switch)."""
    bcfg = config.backend
    bridge = UnitreeDDSBridge(
        mode=bcfg.mode,
        domain_id=bcfg.dds.domain_id,
        network_interface=bcfg.dds.network_interface,
        lowstate_topic=bcfg.dds.lowstate_topic,
        arm_sdk_topic=bcfg.dds.arm_sdk_topic,
        sport_state_topic=bcfg.dds.sport_state_topic,
        control_hz=bcfg.dds.control_hz,
    )
    mjcf_path = _resolve_repo_path(bcfg.assets.mjcf_path)
    scene_bundle = None
    if bcfg.assets.scene_config_path:
        from roboticx_sim_harness.backends.scene_asset_loader import load_scene_config

        scene_bundle = load_scene_config(
            _resolve_repo_path(bcfg.assets.scene_config_path) or bcfg.assets.scene_config_path,
            allow_missing_files=True,
        )
    elif bcfg.assets.pbr_glb_dir or bcfg.assets.compiled_scene_dir:
        from roboticx_sim_harness.backends.scene_asset_loader import load_scene_asset_bundle

        scene_bundle = load_scene_asset_bundle(
            pbr_glb_dir=bcfg.assets.pbr_glb_dir,
            compiled_scene_dir=bcfg.assets.compiled_scene_dir,
            static_visual_euler_deg=bcfg.assets.static_visual_euler_deg,
            allow_missing_files=True,
        )
    sandbox = MuJoCoDryRunSandbox(mjcf_path=mjcf_path, scene_bundle=scene_bundle)
    harness = G1HarnessAPI(
        dds_bridge=bridge,
        sandbox=sandbox,
        perception_provider=perception_provider,
        max_history_image_steps=config.mcp.max_history_image_steps,
    )
    gateway = G1MCPGateway(
        harness=harness,
        skill_library=skill_library,
        server_name=config.mcp.server_name,
        max_history_image_steps=config.mcp.max_history_image_steps,
    )
    return harness, gateway


def run_real_g1_preflight(
    config_root: Optional[Union[str, Path]] = None,
) -> RealG1PreflightReport:
    """Validate parity across all 5 backend configs (incl. sim_mujoco_inspire_v7 & real_g1)."""
    messages: List[str] = []
    checks: Dict[str, bool] = {}

    cfg_genesis = load_harness_config(backend="sim_genesis", config_root=config_root)
    cfg_isaac = load_harness_config(backend="sim_isaaclab", config_root=config_root)
    cfg_mujoco = load_harness_config(backend="sim_mujoco", config_root=config_root)
    cfg_mujoco_v7 = load_harness_config(
        backend="sim_mujoco_inspire_v7", config_root=config_root
    )
    cfg_real = load_harness_config(backend="real_g1", config_root=config_root)
    all_cfgs = (cfg_genesis, cfg_isaac, cfg_mujoco, cfg_mujoco_v7, cfg_real)

    # 1. DDS topic parity & 50Hz control rate
    def _topics(c: HarnessConfig) -> Tuple[str, str, str, float]:
        d = c.backend.dds
        return (d.lowstate_topic, d.arm_sdk_topic, d.sport_state_topic, float(d.control_hz))

    topics_aligned = len({_topics(c) for c in all_cfgs}) == 1
    checks["dds_topics_and_hz_parity"] = topics_aligned
    if not topics_aligned:
        messages.append("DDS topics or control_hz differ across backend configs.")

    # 2. S0 WBC lower-body isolation enabled & locked across all 4 backends
    s0_locked = all(
        c.backend.s0_wbc.enabled and c.backend.s0_wbc.lower_body_locked
        for c in all_cfgs
    )
    checks["s0_wbc_lower_body_locked"] = s0_locked
    if not s0_locked:
        messages.append("S0 WBC lower-body isolation must remain enabled & locked on all backends.")

    # 3. Camera extrinsics SSOT parity & 3 cameras present
    ext_paths = {c.backend.assets.camera_extrinsics_path for c in all_cfgs}
    cam_ok = False
    if len(ext_paths) == 1:
        ext_file = _resolve_repo_path(next(iter(ext_paths)))
        if ext_file is not None and ext_file.exists():
            cams = load_camera_extrinsics(ext_file)
            cam_ok = {c.name for c in cams} == {
                "head_rgbd",
                "left_wrist_rgbd",
                "right_wrist_rgbd",
            }
    checks["camera_extrinsics_ssot_aligned"] = cam_ok
    if not cam_ok:
        messages.append("Camera extrinsics SSOT missing or mismatched across backend configs.")

    # 4. Tight real-robot DDS timeout (<= 0.1 s) & real mode
    timeout_ok = cfg_real.backend.dds.timeout_s <= 0.1 and cfg_real.backend.mode == "real_g1"
    checks["real_g1_timeout_and_mode"] = timeout_ok
    if not timeout_ok:
        messages.append("real_g1 config must set mode='real_g1' and dds.timeout_s <= 0.1.")

    # 5. Config-only routing check: build_harness_from_config(real_cfg) must hit Unitree SDK2 path
    routed_ok = False
    try:
        harness_real, _ = build_harness_from_config(cfg_real)
        routed_ok = harness_real.dds_bridge.mode == "real_g1"
        messages.append("real_g1 backend initialized with live unitree_sdk2py.")
    except RuntimeError as exc:
        if "unitree_sdk2py" in str(exc):
            routed_ok = True
            messages.append("real_g1 routing verified (awaits unitree_sdk2py on target host).")
        else:
            messages.append(f"Unexpected real_g1 initialization error: {exc}")
    checks["real_g1_config_routing"] = routed_ok

    passed = all(checks.values())
    return RealG1PreflightReport(
        passed=passed,
        checks=checks,
        dds_topics_aligned=topics_aligned,
        s0_wbc_locked=s0_locked,
        camera_extrinsics_aligned=cam_ok,
        real_g1_mode_routed=routed_ok,
        arm_sdk_weight_index=ARM_SDK_WEIGHT_INDEX,
        messages=messages,
    )
