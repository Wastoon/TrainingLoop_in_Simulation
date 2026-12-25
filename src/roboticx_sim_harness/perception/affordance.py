"""6D grasp & articulated affordance predictors (AnyGrasp/VLM adapters + geometric)."""

from __future__ import annotations

from typing import List, Optional, Protocol, Tuple

import numpy as np

from roboticx_sim_harness.core.schemas import (
    AffordanceCandidate,
    AffordanceResult,
    ObjectDetection3D,
    Pose6D,
)


class AffordancePredictor(Protocol):
    """Protocol for 6D grasp and functional keypoint affordance prediction."""

    def predict(
        self,
        detection: ObjectDetection3D,
        points_pelvis: np.ndarray,
        task_hint: str = "grasp",
        hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None,
        hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None,
    ) -> AffordanceResult:
        ...


class AnyGraspPredictor:
    """Remote GPU adapter for AnyGrasp 6-DoF grasp pose prediction."""

    def __init__(self, checkpoint_path: str = "checkpoint_detection.tar") -> None:
        try:
            import gsnet  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "AnyGrasp requires `gsnet` / CUDA on the remote GPU DevBox. "
                "Use GeometricAffordancePredictor for local development."
            ) from exc
        self.checkpoint_path = checkpoint_path

    def predict(
        self,
        detection: ObjectDetection3D,
        points_pelvis: np.ndarray,
        task_hint: str = "grasp",
        hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None,
        hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None,
    ) -> AffordanceResult:
        raise NotImplementedError(
            "AnyGraspPredictor inference activates once CUDA weights are mounted on remote GPU."
        )


class VLMKeypointAffordancePredictor:
    """Remote/API adapter for VLM-based functional keypoint affordance prediction."""

    def __init__(self, model_name: str = "gpt-4o") -> None:
        self.model_name = model_name

    def predict(
        self,
        detection: ObjectDetection3D,
        points_pelvis: np.ndarray,
        task_hint: str = "grasp",
        hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None,
        hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None,
    ) -> AffordanceResult:
        raise NotImplementedError(
            "VLMKeypointAffordancePredictor activates once S2 vision API credentials are configured."
        )


class GeometricAffordancePredictor:
    """Deterministic geometric 6D affordance generator from object 3D pose & pointcloud."""

    def predict(
        self,
        detection: ObjectDetection3D,
        points_pelvis: np.ndarray,
        task_hint: str = "grasp",
        hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None,
        hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None,
    ) -> AffordanceResult:
        p = detection.pose_pelvis
        sx, sy, sz = detection.bbox_size_m
        rec_arm = "left" if p.y >= 0.0 else "right"
        base_score = max(0.1, 1.0 - detection.diagnostics.occlusion_ratio)

        # Estimate handle/top keypoint directly from pointcloud when present
        top_z = float(np.percentile(points_pelvis[:, 2], 95)) if points_pelvis.size else (p.z + 0.5 * sz)
        candidates: List[AffordanceCandidate] = []

        if hinge_pivot_pelvis is not None and hinge_axis_pelvis is not None:
            candidates.append(
                AffordanceCandidate(
                    candidate_id=f"{detection.object_id}_door_arc_0",
                    affordance_type="door_arc_grasp",
                    grasp_pose_pelvis=Pose6D(
                        x=p.x - 0.03, y=p.y, z=p.z, roll=0.0, pitch=0.0, yaw=p.yaw
                    ),
                    approach_axis=(1.0, 0.0, 0.0),
                    keypoint_pelvis=(p.x, p.y, p.z),
                    score=round(base_score, 4),
                    recommended_arm=rec_arm,  # type: ignore[arg-type]
                )
            )
        elif task_hint in ("pull", "drawer", "open"):
            candidates.append(
                AffordanceCandidate(
                    candidate_id=f"{detection.object_id}_handle_pull_0",
                    affordance_type="handle_pull",
                    grasp_pose_pelvis=Pose6D(
                        x=p.x - max(0.03, 0.5 * sx),
                        y=p.y,
                        z=p.z,
                        roll=0.0,
                        pitch=0.0,
                        yaw=0.0,
                    ),
                    approach_axis=(-1.0, 0.0, 0.0),
                    keypoint_pelvis=(p.x - 0.5 * sx, p.y, p.z),
                    score=round(base_score, 4),
                    recommended_arm=rec_arm,  # type: ignore[arg-type]
                )
            )

        # Side grasp candidate
        candidates.append(
            AffordanceCandidate(
                candidate_id=f"{detection.object_id}_side_grasp_0",
                affordance_type="side_grasp",
                grasp_pose_pelvis=Pose6D(
                    x=p.x - max(0.03, 0.45 * sx),
                    y=p.y,
                    z=p.z,
                    roll=0.0,
                    pitch=0.0,
                    yaw=p.yaw,
                ),
                approach_axis=(1.0, 0.0, 0.0),
                keypoint_pelvis=(p.x, p.y, p.z),
                score=round(base_score * 0.96, 4),
                recommended_arm=rec_arm,  # type: ignore[arg-type]
            )
        )
        # Top-down grasp candidate
        candidates.append(
            AffordanceCandidate(
                candidate_id=f"{detection.object_id}_top_grasp_1",
                affordance_type="top_grasp",
                grasp_pose_pelvis=Pose6D(
                    x=p.x,
                    y=p.y,
                    z=top_z + 0.03,
                    roll=0.0,
                    pitch=1.5708,
                    yaw=p.yaw,
                ),
                approach_axis=(0.0, 0.0, -1.0),
                keypoint_pelvis=(p.x, p.y, top_z),
                score=round(base_score * 0.90, 4),
                recommended_arm=rec_arm,  # type: ignore[arg-type]
            )
        )
        candidates.sort(key=lambda c: c.score, reverse=True)
        return AffordanceResult(
            object_id=detection.object_id,
            task_hint=task_hint,
            candidates=candidates,
            hinge_pivot_pelvis=hinge_pivot_pelvis,
            hinge_axis_pelvis=hinge_axis_pelvis,
        )
