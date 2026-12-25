"""Isaac Lab simulation & S0 WBC integration contract (remote GPU DevBox)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from roboticx_sim_harness.backends.camera_alignment import load_camera_extrinsics


@dataclass
class IsaacLabBridgeConfig:
    """Configuration contract for running G1 29-DOF inside Isaac Lab on the GPU DevBox."""

    usd_path: str = "assets/g1_29dof/usd/g1_29dof.patched.usd"
    camera_extrinsics_path: str = "assets/g1_29dof/cameras/wrist_cameras_extrinsics.json"
    dds_domain_id: int = 0
    network_interface: str = "lo"
    lowstate_topic: str = "rt/lowstate"
    arm_sdk_topic: str = "rt/arm_sdk"
    sport_state_topic: str = "rt/sportmodestate"
    s0_wbc_policy_name: str = "g1_29dof_standing_wbc_v1"
    s0_wbc_checkpoint: Optional[str] = None
    headless: bool = True
    use_rtx_cameras: bool = True
    physics_dt: float = 0.005
    render_dt: float = 0.02
    expected_cameras: List[str] = field(
        default_factory=lambda: ["head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"]
    )


class IsaacLabSimBridge:
    """Phase 0 contract class verified locally and launched on the remote GPU DevBox."""

    def __init__(self, config: Optional[IsaacLabBridgeConfig] = None) -> None:
        self.config = config or IsaacLabBridgeConfig()
        self._s0_wbc_attached: bool = False

    def validate_camera_contract(self) -> Dict[str, Any]:
        """Verify all expected head & wrist cameras exist in the extrinsics SSOT."""
        cams = load_camera_extrinsics(self.config.camera_extrinsics_path)
        names = [c.name for c in cams]
        missing = [n for n in self.config.expected_cameras if n not in names]
        if missing:
            raise ValueError(f"Missing cameras in extrinsics SSOT: {missing}")
        return {
            "cameras_found": names,
            "extrinsics_path": self.config.camera_extrinsics_path,
            "usd_exists": Path(self.config.usd_path).exists(),
            "dds_topics": {
                "lowstate": self.config.lowstate_topic,
                "arm_sdk": self.config.arm_sdk_topic,
                "sport_state": self.config.sport_state_topic,
            },
            "s0_wbc_policy": self.config.s0_wbc_policy_name,
        }

    def attach_s0_wbc(self) -> None:
        """Attach resident S0 WBC standing policy inside Isaac Lab (remote GPU only)."""
        try:
            import isaaclab  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Isaac Lab is not installed on this machine. "
                "Run setup_remote_env.sh on the remote Linux GPU DevBox first."
            ) from exc
        self._s0_wbc_attached = True
