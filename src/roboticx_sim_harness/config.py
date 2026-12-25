"""Unified YAML configuration loader with zero-dependency Python fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - local macOS dev fallback
    yaml = None


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "" or val.lower() in ("null", "none", "~"):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_top_level_commas(inner)]
    try:
        if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
            return int(val)
        return float(val)
    except ValueError:
        return val


def _split_top_level_commas(text: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_single = False
    in_double = False
    for ch in text:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _parse_yaml_subset(text: str) -> Dict[str, Any]:
    """Deterministic parser for indentation-based YAML subsets."""
    tokens: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return {}

    def parse_block(index: int, min_indent: int) -> Tuple[Any, int]:
        indent, content = tokens[index]
        if content.startswith("- "):
            items: List[Any] = []
            while index < len(tokens):
                cur_indent, cur_content = tokens[index]
                if cur_indent < min_indent or not cur_content.startswith("- "):
                    break
                if cur_indent != indent:
                    break
                item_str = cur_content[2:].strip()
                items.append(_parse_scalar(item_str))
                index += 1
            return items, index

        mapping: Dict[str, Any] = {}
        while index < len(tokens):
            cur_indent, cur_content = tokens[index]
            if cur_indent < min_indent:
                break
            if cur_indent != indent:
                break
            if ":" not in cur_content:
                raise ValueError(f"Invalid YAML line: {cur_content!r}")
            key, rest = cur_content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            index += 1
            if rest == "":
                if index < len(tokens) and tokens[index][0] > cur_indent:
                    nested, index = parse_block(index, tokens[index][0])
                    mapping[key] = nested
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(rest)
        return mapping, index

    root, _ = parse_block(0, tokens[0][0])
    if not isinstance(root, dict):
        raise ValueError("Top-level YAML config must be a mapping.")
    return root


def load_yaml_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML file using PyYAML when available, otherwise pure-Python fallback."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
        return {} if data is None else dict(data)
    return _parse_yaml_subset(text)


class DDSConfig(BaseModel):
    domain_id: int = 0
    network_interface: str = "lo"
    lowstate_topic: str = "rt/lowstate"
    arm_sdk_topic: str = "rt/arm_sdk"
    sport_state_topic: str = "rt/sportmodestate"
    hand_type: Literal["inspire_5finger", "dex3_1", "parallel_jaw"] = "inspire_5finger"
    inspire_cmd_topic: str = "rt/inspire/cmd"
    inspire_state_topic: str = "rt/inspire/state"
    control_hz: float = 50.0
    timeout_s: float = 0.2


class BackendAssetsConfig(BaseModel):
    usd_path: Optional[str] = None
    mjcf_path: Optional[str] = None
    camera_extrinsics_path: str = "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
    scene_config_path: Optional[str] = None
    pbr_glb_dir: Optional[str] = None
    compiled_scene_dir: Optional[str] = None
    use_static_collision_boxes: bool = True
    static_visual_euler_deg: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class S0WBCConfig(BaseModel):
    enabled: bool = True
    policy_name: str = "g1_29dof_standing_wbc_v1"
    checkpoint_path: Optional[str] = None
    lower_body_locked: bool = True
    s0_controls_waist: bool = False
    v7_onnx_path: Optional[str] = None
    v7_onnx_env: str = "OMNI_NSM_V7_ONNX"
    dexgrasp_onnx_path: Optional[str] = None
    dexgrasp_onnx_env: str = "DEXGRASP_INSPIRE_ONNX"
    dexgrasp_meta_path: Optional[str] = None
    dexgrasp_meta_env: str = "DEXGRASP_INSPIRE_META"
    v6_41dof_onnx_path: Optional[str] = None
    v6_41dof_onnx_env: str = "OMNI_NSM_V6_41DOF_ONNX"
    inspire_mjcf_path: Optional[str] = None
    inspire_mjcf_env: str = "G1_INSPIRE_MJCF_PATH"


class SimRuntimeConfig(BaseModel):
    headless: bool = True
    use_rtx_cameras: bool = False
    physics_dt: float = 0.002
    render_dt: float = 0.02
    backend_device: Literal["gpu", "cpu"] = "gpu"
    renderer: Literal["rasterizer", "raytracer", "egl"] = "rasterizer"
    n_envs: int = 1
    use_pbr: bool = True
    antialiasing: bool = False
    domain_randomization: bool = False


class BackendConfig(BaseModel):
    backend: Literal[
        "sim_genesis",
        "sim_isaaclab",
        "sim_mujoco",
        "sim_mujoco_inspire_v7",
        "real_g1",
    ]
    mode: Literal["mock", "sim_dds", "real_g1"]
    dds: DDSConfig = Field(default_factory=DDSConfig)
    assets: BackendAssetsConfig = Field(default_factory=BackendAssetsConfig)
    s0_wbc: S0WBCConfig = Field(default_factory=S0WBCConfig)
    sim: SimRuntimeConfig = Field(default_factory=SimRuntimeConfig)


class S2ModelConfig(BaseModel):
    provider: Literal["local_vllm", "deepseek", "openai", "openai_internal"]
    protocol: str = "openai_compatible"
    base_url: str
    base_url_env: Optional[str] = None
    model: str
    model_env: Optional[str] = None
    api_key_env: str
    supports_vision: bool = False
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 60.0


class MCPServerConfig(BaseModel):
    transport: Literal["stdio", "streamable-http"]
    server_name: str = "roboticx-g1-harness"
    host: str = "127.0.0.1"
    port: int = 8765
    path: str = "/mcp"
    max_history_image_steps: int = 3
    enable_skill_resources: bool = True


class S1DatasetConfig(BaseModel):
    format: str = "lerobot_hdf5"
    output_dir: str = "data/episodes"
    recording_hz: float = 30.0
    min_recording_hz: float = 20.0
    max_recording_hz: float = 50.0
    require_success_only: bool = True
    cameras: List[str] = Field(
        default_factory=lambda: ["head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"]
    )


class S1TrainParamsConfig(BaseModel):
    min_episodes_to_trigger: int = 50
    batch_size: int = 16
    max_steps: int = 20000
    learning_rate: float = 1e-4
    chunk_size: int = 32
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints/s1"


class S1HotReloadConfig(BaseModel):
    enabled: bool = True
    heldout_min_success_rate: float = 0.60
    target_tool: str = "run_s1_skill"


class S1TrainingConfig(BaseModel):
    policy_family: Literal["act", "diffusion_policy"] = "act"
    supported_families: List[str] = Field(
        default_factory=lambda: ["act", "diffusion_policy"]
    )
    dataset: S1DatasetConfig = Field(default_factory=S1DatasetConfig)
    training: S1TrainParamsConfig = Field(default_factory=S1TrainParamsConfig)
    hot_reload: S1HotReloadConfig = Field(default_factory=S1HotReloadConfig)


class HarnessConfig(BaseModel):
    backend: BackendConfig
    s2_model: S2ModelConfig
    mcp: MCPServerConfig
    s1_training: S1TrainingConfig


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_harness_config(
    backend: str = "sim_mujoco",
    s2_model: str = "local_vllm",
    mcp_transport: str = "stdio",
    training_profile: str = "s1_lightweight_lerobot",
    config_root: Optional[Union[str, Path]] = None,
) -> HarnessConfig:
    """Load the composed Harness configuration from YAML files."""
    root = Path(config_root) if config_root is not None else get_repo_root() / "configs"
    mcp_name = mcp_transport.replace("-", "_")
    backend_cfg = BackendConfig(**load_yaml_file(root / "backends" / f"{backend}.yaml"))
    s2_cfg = S2ModelConfig(**load_yaml_file(root / "s2_models" / f"{s2_model}.yaml"))
    mcp_cfg = MCPServerConfig(**load_yaml_file(root / "mcp" / f"{mcp_name}.yaml"))
    s1_cfg = S1TrainingConfig(
        **load_yaml_file(root / "training" / f"{training_profile}.yaml")
    )
    return HarnessConfig(
        backend=backend_cfg,
        s2_model=s2_cfg,
        mcp=mcp_cfg,
        s1_training=s1_cfg,
    )
