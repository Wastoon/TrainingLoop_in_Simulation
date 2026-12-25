"""Shared RGB-D frame, 2D detection, and segmentation mask dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, Mapping, Optional, Protocol, Tuple

import numpy as np

from roboticx_sim_harness.core.schemas import CameraExtrinsics


@dataclass
class RGBDFrame:
    """Single synchronized RGB-D camera observation with link-to-pelvis kinematics."""

    camera_name: str
    parent_link: str
    extrinsics: CameraExtrinsics
    T_pelvis_link: np.ndarray  # (4, 4)
    depth_m: np.ndarray  # (H, W) float64, 0.0 means invalid/background
    rgb: np.ndarray  # (H, W, 3) uint8
    instance_id_map: Optional[np.ndarray] = None  # (H, W) int32, 0=background
    object_id_to_index: Dict[str, int] = field(default_factory=dict)
    timestamp_s: float = field(default_factory=time.time)


@dataclass(frozen=True)
class Detection2D:
    """2D open-vocabulary detection result."""

    label: str
    score: float
    bbox_xyxy: Tuple[int, int, int, int]
    object_id: Optional[str] = None


@dataclass
class Mask2D:
    """Binary instance segmentation mask with optional expected unoccluded area."""

    label: str
    score: float
    mask: np.ndarray  # (H, W) bool
    object_id: Optional[str] = None
    visible_area_px: int = 0
    expected_area_px: int = 0


class CameraObservationProvider(Protocol):
    """Unified source of synchronized RGB-D frames (synthetic, Isaac Lab, or RealSense)."""

    def capture_frame(
        self, camera_name: str, q_upper: Mapping[str, float]
    ) -> RGBDFrame:
        ...
