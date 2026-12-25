"""Open-vocabulary 2D detectors and SAM 2 segmentors (remote GPU adapters + local stub)."""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol

import numpy as np

from roboticx_sim_harness.perception.rgbd_types import Detection2D, Mask2D, RGBDFrame
from roboticx_sim_harness.perception.synthetic_rgbd import SyntheticRGBDScene


class OpenVocabDetector2D(Protocol):
    """Open-vocabulary 2D bounding-box detector interface."""

    def detect(
        self, frame: RGBDFrame, text_query: str, score_threshold: float = 0.25
    ) -> List[Detection2D]:
        ...


class Segmentor2D(Protocol):
    """Promptable 2D instance mask segmentor interface."""

    def segment(
        self, frame: RGBDFrame, detection: Detection2D
    ) -> Optional[Mask2D]:
        ...


class GroundingDINODetector:
    """Remote GPU adapter for GroundingDINO open-vocabulary detection."""

    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-base") -> None:
        try:
            import transformers  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "GroundingDINO requires `transformers` + PyTorch on the remote GPU DevBox. "
                "Use SyntheticOpenVocabDetectorAndSegmentor for local development."
            ) from exc
        self.model_id = model_id

    def detect(
        self, frame: RGBDFrame, text_query: str, score_threshold: float = 0.25
    ) -> List[Detection2D]:
        raise NotImplementedError(
            "GroundingDINODetector inference loop activates once weights are mounted on remote GPU."
        )


class Florence2Detector:
    """Remote GPU adapter for Microsoft Florence-2 open-vocabulary grounding."""

    def __init__(self, model_id: str = "microsoft/Florence-2-large") -> None:
        try:
            import transformers  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Florence-2 requires `transformers` + PyTorch on the remote GPU DevBox. "
                "Use SyntheticOpenVocabDetectorAndSegmentor for local development."
            ) from exc
        self.model_id = model_id

    def detect(
        self, frame: RGBDFrame, text_query: str, score_threshold: float = 0.25
    ) -> List[Detection2D]:
        raise NotImplementedError(
            "Florence2Detector inference loop activates once weights are mounted on remote GPU."
        )


class SAM2Segmentor:
    """Remote GPU adapter for Meta SAM 2 promptable segmentation."""

    def __init__(self, checkpoint_path: str = "sam2_hiera_large.pt") -> None:
        try:
            import sam2  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "SAM 2 requires `sam2` + PyTorch on the remote GPU DevBox. "
                "Use SyntheticOpenVocabDetectorAndSegmentor for local development."
            ) from exc
        self.checkpoint_path = checkpoint_path

    def segment(self, frame: RGBDFrame, detection: Detection2D) -> Optional[Mask2D]:
        raise NotImplementedError(
            "SAM2Segmentor inference loop activates once weights are mounted on remote GPU."
        )


class SyntheticOpenVocabDetectorAndSegmentor:
    """Deterministic Z-buffer-backed detector & segmentor for local Phase 2 testing."""

    def __init__(self, scene: SyntheticRGBDScene) -> None:
        self.scene = scene

    def _matches_query(self, obj_id: str, query: str) -> float:
        if query.strip() in ("*", "all", ""):
            return 1.0
        obj = self.scene.objects.get(obj_id)
        if obj is None or obj.is_occluder:
            return 0.0
        q = query.strip().lower()
        if q == obj_id.lower():
            return 1.0
        haystack = f"{obj_id} {obj.label} {obj.category}".lower()
        if q in haystack:
            return 0.95
        q_tokens = [tok for tok in q.replace("_", " ").split() if tok]
        if not q_tokens:
            return 0.0
        hits = sum(1 for tok in q_tokens if tok in haystack)
        return (hits / len(q_tokens)) * 0.9

    def detect(
        self, frame: RGBDFrame, text_query: str, score_threshold: float = 0.25
    ) -> List[Detection2D]:
        if frame.instance_id_map is None:
            return []
        detections: List[Detection2D] = []
        inst_map = frame.instance_id_map

        for obj_id, obj_idx in frame.object_id_to_index.items():
            obj = self.scene.objects.get(obj_id)
            if obj is None or obj.is_occluder:
                continue
            score = self._matches_query(obj_id, text_query)
            if score < score_threshold:
                continue
            ys, xs = np.nonzero(inst_map == obj_idx)
            if ys.size < 4:
                continue
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            detections.append(
                Detection2D(
                    label=obj.label,
                    score=round(score, 4),
                    bbox_xyxy=bbox,
                    object_id=obj_id,
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections

    def segment(self, frame: RGBDFrame, detection: Detection2D) -> Optional[Mask2D]:
        if frame.instance_id_map is None or detection.object_id is None:
            return None
        obj_idx = frame.object_id_to_index.get(detection.object_id)
        if obj_idx is None:
            return None
        mask = frame.instance_id_map == obj_idx
        visible_px = int(np.count_nonzero(mask))
        if visible_px == 0:
            return None
        # Standard simulator modal-vs-amodal visibility pixel count (does not leak 3D pose)
        expected_px = max(
            visible_px,
            self.scene.get_unoccluded_pixel_count(frame.camera_name, detection.object_id),
        )
        return Mask2D(
            label=detection.label,
            score=detection.score,
            mask=mask,
            object_id=detection.object_id,
            visible_area_px=visible_px,
            expected_area_px=expected_px,
        )
