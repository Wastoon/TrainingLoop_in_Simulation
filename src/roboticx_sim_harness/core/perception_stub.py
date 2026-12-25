"""Perception provider protocol and deterministic Phase 1 simulation stub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from roboticx_sim_harness.core.schemas import (
    AffordanceCandidate,
    AffordanceResult,
    ObjectDetection3D,
    PerceptionDiagnostics,
    Pose6D,
)


@dataclass
class SceneObjectRecord:
    """Ground-truth/mock object record registered for Phase 1 perception stubs."""

    object_id: str
    label: str
    pose_pelvis: Pose6D
    bbox_size_m: Tuple[float, float, float] = (0.08, 0.08, 0.12)
    occlusion_ratio: float = 0.0
    pose_uncertainty_m: float = 0.005
    affordance_type: str = "grasp"
    hinge_pivot_pelvis: Optional[Tuple[float, float, float]] = None
    hinge_axis_pelvis: Optional[Tuple[float, float, float]] = None


class PerceptionProvider(Protocol):
    """Protocol implemented by Phase 1 stub and Phase 2 GroundingDINO/SAM2/AnyGrasp."""

    def scan_environment(
        self,
        camera_ids: Optional[Sequence[str]] = None,
        include_pointcloud: bool = False,
    ) -> List[ObjectDetection3D]:
        ...

    def locate_object_3d(
        self,
        object_query: str,
        prefer_cameras: Optional[Sequence[str]] = None,
    ) -> Optional[ObjectDetection3D]:
        ...

    def detect_affordance(
        self,
        object_id: str,
        task_hint: str = "grasp",
    ) -> Optional[AffordanceResult]:
        ...


class SimScenePerceptionProvider:
    """Deterministic Phase 1 perception provider backed by an injectable scene registry."""

    def __init__(self, objects: Optional[Sequence[SceneObjectRecord]] = None) -> None:
        self._objects: Dict[str, SceneObjectRecord] = {}
        for obj in objects or ():
            self.register_object(obj)

    def register_object(self, record: SceneObjectRecord) -> None:
        self._objects[record.object_id] = record

    def remove_object(self, object_id: str) -> None:
        self._objects.pop(object_id, None)

    def _to_detection(self, rec: SceneObjectRecord) -> ObjectDetection3D:
        vis = max(0.0, min(1.0, 1.0 - rec.occlusion_ratio))
        rec_arm = "left" if rec.pose_pelvis.y < 0.0 else "right"
        tilt_risk = min(1.0, rec.pose_uncertainty_m / 0.05)
        diag = PerceptionDiagnostics(
            target_object_id=rec.object_id,
            visibility_score=round(vis, 4),
            occlusion_ratio=round(rec.occlusion_ratio, 4),
            pose_uncertainty_m=round(rec.pose_uncertainty_m, 4),
            tilt_risk_score=round(tilt_risk, 4),
            recommended_inspect_arm=(
                rec_arm if (rec.occlusion_ratio > 0.50 or rec.pose_uncertainty_m > 0.03) else None
            ),
            notes=(
                "High occlusion or pose uncertainty; wrist inspection recommended."
                if (rec.occlusion_ratio > 0.50 or rec.pose_uncertainty_m > 0.03)
                else "Object clearly visible."
            ),
        )
        return ObjectDetection3D(
            object_id=rec.object_id,
            label=rec.label,
            pose_pelvis=rec.pose_pelvis,
            bbox_size_m=rec.bbox_size_m,
            confidence=round(max(0.1, vis), 4),
            diagnostics=diag,
        )

    def scan_environment(
        self,
        camera_ids: Optional[Sequence[str]] = None,
        include_pointcloud: bool = False,
    ) -> List[ObjectDetection3D]:
        del camera_ids, include_pointcloud
        return [self._to_detection(rec) for rec in self._objects.values()]

    def locate_object_3d(
        self,
        object_query: str,
        prefer_cameras: Optional[Sequence[str]] = None,
    ) -> Optional[ObjectDetection3D]:
        del prefer_cameras
        query_lower = object_query.strip().lower()
        if object_query in self._objects:
            return self._to_detection(self._objects[object_query])
        for rec in self._objects.values():
            if query_lower in rec.object_id.lower() or query_lower in rec.label.lower():
                return self._to_detection(rec)
        return None

    def detect_affordance(
        self,
        object_id: str,
        task_hint: str = "grasp",
    ) -> Optional[AffordanceResult]:
        rec = self._objects.get(object_id)
        if rec is None:
            return None
        arm = "left" if rec.pose_pelvis.y >= 0.0 else "right"
        keypoint = (rec.pose_pelvis.x, rec.pose_pelvis.y, rec.pose_pelvis.z)
        cand = AffordanceCandidate(
            candidate_id=f"{object_id}_{task_hint}_0",
            affordance_type=rec.affordance_type if task_hint == "grasp" else task_hint,
            grasp_pose_pelvis=Pose6D(
                x=rec.pose_pelvis.x - 0.04,
                y=rec.pose_pelvis.y,
                z=rec.pose_pelvis.z,
                roll=rec.pose_pelvis.roll,
                pitch=rec.pose_pelvis.pitch,
                yaw=rec.pose_pelvis.yaw,
            ),
            approach_axis=(1.0, 0.0, 0.0),
            keypoint_pelvis=keypoint,
            score=round(max(0.1, 1.0 - rec.occlusion_ratio), 4),
            recommended_arm=arm,  # type: ignore[arg-type]
        )
        return AffordanceResult(
            object_id=object_id,
            task_hint=task_hint,
            candidates=[cand],
            hinge_pivot_pelvis=rec.hinge_pivot_pelvis,
            hinge_axis_pelvis=rec.hinge_axis_pelvis,
        )
