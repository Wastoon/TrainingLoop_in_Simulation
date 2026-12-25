"""OpenPerceptionPipeline uniting 2D detection, SAM2, 3D fusion, and active vision."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from roboticx_sim_harness.core.g1_specs import ArmName
from roboticx_sim_harness.core.schemas import (
    AffordanceResult,
    ErrorCode,
    ExecutionStatus,
    ObjectDetection3D,
    PerceptionDiagnostics,
    Pose6D,
)
from roboticx_sim_harness.perception.affordance import (
    AffordancePredictor,
    AnyGraspPredictor,
    GeometricAffordancePredictor,
)
from roboticx_sim_harness.perception.detectors import (
    GroundingDINODetector,
    OpenVocabDetector2D,
    SAM2Segmentor,
    Segmentor2D,
    SyntheticOpenVocabDetectorAndSegmentor,
)
from roboticx_sim_harness.perception.geometry_3d import (
    ViewObservation,
    backproject_mask_to_pelvis,
    camera_origin_in_pelvis,
    diagnose_occlusion_and_uncertainty,
    estimate_3d_pose_from_single_view,
    fuse_multiview_observations,
)
from roboticx_sim_harness.perception.rgbd_types import CameraObservationProvider
from roboticx_sim_harness.perception.synthetic_rgbd import SyntheticRGBDScene


class OpenPerceptionPipeline:
    """Implements ``PerceptionProvider`` with multi-view RGB-D fusion & occlusion diagnostics."""

    def __init__(
        self,
        camera_provider: CameraObservationProvider,
        detector: OpenVocabDetector2D,
        segmentor: Segmentor2D,
        affordance_predictor: Optional[AffordancePredictor] = None,
        q_provider: Optional[Callable[[], Mapping[str, float]]] = None,
        scene_meta: Optional[SyntheticRGBDScene] = None,
    ) -> None:
        self.camera_provider = camera_provider
        self.detector = detector
        self.segmentor = segmentor
        self.affordance_predictor: AffordancePredictor = (
            affordance_predictor or GeometricAffordancePredictor()
        )
        self._q_provider = q_provider or (lambda: {})
        self._scene_meta = scene_meta
        self._view_cache: Dict[str, Dict[str, ViewObservation]] = {}
        self._last_detections: Dict[str, ObjectDetection3D] = {}

    def clear_cache(self, object_id: Optional[str] = None) -> None:
        if object_id is None:
            self._view_cache.clear()
            self._last_detections.clear()
        else:
            self._view_cache.pop(object_id, None)
            self._last_detections.pop(object_id, None)

    def _choose_inspect_arm(self, pose_pelvis: Pose6D) -> ArmName:
        # Select the arm on the same lateral side (shorter reach, clearest side viewpoint)
        return "left" if pose_pelvis.y >= 0.0 else "right"

    def _build_detection(
        self,
        object_id: str,
        label: str,
    ) -> Optional[ObjectDetection3D]:
        obs_map = self._view_cache.get(object_id, {})
        if not obs_map:
            return None
        obs_list = list(obs_map.values())
        pose, bbox_size, occ_ratio, unc_m = fuse_multiview_observations(obs_list)
        tilt_risk = max(0.0, min(1.0, 0.7 * occ_ratio + 0.3 * (unc_m / 0.06)))
        high_risk = occ_ratio > 0.50 or unc_m > 0.03
        rec_arm = self._choose_inspect_arm(pose) if high_risk else None
        cam_names = sorted(obs_map.keys())
        notes = (
            f"Views={cam_names}; high occlusion/uncertainty, inspect with {rec_arm} wrist camera."
            if high_risk
            else f"Views={cam_names}; object clearly visible."
        )
        diag = PerceptionDiagnostics(
            target_object_id=object_id,
            visibility_score=round(max(0.0, 1.0 - occ_ratio), 4),
            occlusion_ratio=occ_ratio,
            pose_uncertainty_m=unc_m,
            tilt_risk_score=round(tilt_risk, 4),
            recommended_inspect_arm=rec_arm,
            notes=notes,
        )
        det = ObjectDetection3D(
            object_id=object_id,
            label=label,
            pose_pelvis=pose,
            bbox_size_m=bbox_size,
            confidence=round(max(0.1, 1.0 - occ_ratio), 4),
            diagnostics=diag,
        )
        self._last_detections[object_id] = det
        return det

    def _observe_camera(
        self,
        camera_name: str,
        query: str,
        q_upper: Mapping[str, float],
    ) -> List[str]:
        frame = self.camera_provider.capture_frame(camera_name, q_upper)
        detections_2d = self.detector.detect(frame, text_query=query)
        cam_origin = camera_origin_in_pelvis(frame)
        updated_ids: List[str] = []

        for det2d in detections_2d:
            mask2d = self.segmentor.segment(frame, det2d)
            if mask2d is None:
                continue
            pts = backproject_mask_to_pelvis(frame, mask2d.mask)
            if pts.shape[0] < 4:
                continue
            occ, unc, tilt = diagnose_occlusion_and_uncertainty(
                frame=frame,
                mask=mask2d.mask,
                expected_area_px=mask2d.expected_area_px,
                points_pelvis=pts,
            )
            pose_est, bbox_est = estimate_3d_pose_from_single_view(
                points_pelvis=pts,
                camera_origin_pelvis=cam_origin,
                occlusion_ratio=occ,
            )
            obj_id = mask2d.object_id or det2d.label
            self._view_cache.setdefault(obj_id, {})[camera_name] = ViewObservation(
                camera_name=camera_name,
                points_pelvis=pts,
                camera_origin_pelvis=cam_origin,
                occlusion_ratio=occ,
                pose_uncertainty_m=unc,
                tilt_risk_score=tilt,
                visible_area_px=mask2d.visible_area_px,
                estimated_pose=pose_est,
                estimated_bbox_size_m=bbox_est,
            )
            updated_ids.append(obj_id)
        return updated_ids

    def scan_environment(
        self,
        camera_ids: Optional[Sequence[str]] = None,
        include_pointcloud: bool = False,
    ) -> List[ObjectDetection3D]:
        del include_pointcloud
        cams = list(camera_ids) if camera_ids else ["head_rgbd"]
        q_upper = self._q_provider()
        found_ids: Dict[str, str] = {}
        for cam_name in cams:
            ids = self._observe_camera(cam_name, query="*", q_upper=q_upper)
            for oid in ids:
                label = oid
                if self._scene_meta and oid in self._scene_meta.objects:
                    label = self._scene_meta.objects[oid].label
                found_ids[oid] = label

        results: List[ObjectDetection3D] = []
        for oid, label in found_ids.items():
            det = self._build_detection(oid, label)
            if det is not None:
                results.append(det)
        return results

    def locate_object_3d(
        self,
        object_query: str,
        prefer_cameras: Optional[Sequence[str]] = None,
    ) -> Optional[ObjectDetection3D]:
        cams = list(prefer_cameras) if prefer_cameras else ["head_rgbd"]
        q_upper = self._q_provider()
        matched_ids: List[str] = []
        for cam_name in cams:
            ids = self._observe_camera(cam_name, query=object_query, q_upper=q_upper)
            for oid in ids:
                if oid not in matched_ids:
                    matched_ids.append(oid)

        if not matched_ids:
            # Check cache if already seen under exact id
            if object_query in self._last_detections:
                return self._last_detections[object_query]
            return None

        best_id = matched_ids[0]
        label = best_id
        if self._scene_meta and best_id in self._scene_meta.objects:
            label = self._scene_meta.objects[best_id].label
        return self._build_detection(best_id, label)

    def detect_affordance(
        self,
        object_id: str,
        task_hint: str = "grasp",
    ) -> Optional[AffordanceResult]:
        det = self._last_detections.get(object_id)
        if det is None:
            det = self.locate_object_3d(object_id)
        if det is None:
            return None
        obs_map = self._view_cache.get(object_id, {})
        pts_list = [o.points_pelvis for o in obs_map.values() if o.points_pelvis.size > 0]
        pts = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), dtype=np.float64)

        hinge_pivot = None
        hinge_axis = None
        if self._scene_meta and object_id in self._scene_meta.objects:
            meta = self._scene_meta.objects[object_id]
            hinge_pivot = meta.hinge_pivot_pelvis
            hinge_axis = meta.hinge_axis_pelvis

        return self.affordance_predictor.predict(
            detection=det,
            points_pelvis=pts,
            task_hint=task_hint,
            hinge_pivot_pelvis=hinge_pivot,
            hinge_axis_pelvis=hinge_axis,
        )


def run_active_vision_refinement(
    harness: Any,
    pipeline: OpenPerceptionPipeline,
    object_query: str,
    inspect_distance_m: float = 0.22,
    inspect_elevation_deg: float = 22.0,
    inspect_azimuth_deg: float = 38.0,
) -> Dict[str, Any]:
    """Closed-loop active wrist inspection when ``head_rgbd`` reports high occlusion."""
    initial_trace = harness.locate_object_3d(object_query, prefer_cameras=["head_rgbd"])
    if initial_trace.perception is None:
        return {
            "triggered": False,
            "initial_status": initial_trace.status.value,
            "error": initial_trace.message,
        }
    det_init = initial_trace.arguments["detection"]
    init_pose = Pose6D(**det_init["pose_pelvis"])
    init_occ = float(initial_trace.perception.occlusion_ratio)
    triggered = initial_trace.error_code == ErrorCode.VISUAL_OCCLUSION_AND_TILT_RISK
    if not triggered:
        return {
            "triggered": False,
            "initial_pose": init_pose,
            "refined_pose": init_pose,
            "initial_occlusion_ratio": init_occ,
            "refined_occlusion_ratio": init_occ,
            "inspect_status": ExecutionStatus.SUCCESS.value,
        }

    arm = initial_trace.perception.recommended_inspect_arm or ("left" if init_pose.y >= 0.0 else "right")
    az = abs(inspect_azimuth_deg) if arm == "left" else -abs(inspect_azimuth_deg)
    inspect_trace = harness.move_arm_to_inspect(
        arm=arm,
        target_point_pelvis=[init_pose.x, init_pose.y, init_pose.z],
        distance_m=inspect_distance_m,
        elevation_deg=inspect_elevation_deg,
        azimuth_deg=az,
        duration_s=1.0,
        avoid_obstacles=False,
    )
    if inspect_trace.status != ExecutionStatus.SUCCESS:
        return {
            "triggered": True,
            "inspect_arm": arm,
            "inspect_status": inspect_trace.status.value,
            "inspect_error": inspect_trace.message,
            "initial_pose": init_pose,
            "refined_pose": init_pose,
            "initial_occlusion_ratio": init_occ,
            "refined_occlusion_ratio": init_occ,
        }

    refined_trace = harness.locate_object_3d(
        object_query, prefer_cameras=[f"{arm}_wrist_rgbd", "head_rgbd"]
    )
    det_ref = refined_trace.arguments.get("detection", det_init)
    refined_pose = Pose6D(**det_ref["pose_pelvis"])
    refined_occ = (
        float(refined_trace.perception.occlusion_ratio)
        if refined_trace.perception is not None
        else init_occ
    )
    return {
        "triggered": True,
        "inspect_arm": arm,
        "inspect_status": inspect_trace.status.value,
        "initial_pose": init_pose,
        "refined_pose": refined_pose,
        "initial_occlusion_ratio": init_occ,
        "refined_occlusion_ratio": refined_occ,
        "initial_uncertainty_m": float(initial_trace.perception.pose_uncertainty_m),
        "refined_uncertainty_m": (
            float(refined_trace.perception.pose_uncertainty_m)
            if refined_trace.perception is not None
            else float(initial_trace.perception.pose_uncertainty_m)
        ),
    }


def create_perception_pipeline(
    mode: str = "synthetic",
    scene: Optional[SyntheticRGBDScene] = None,
    q_provider: Optional[Callable[[], Mapping[str, float]]] = None,
) -> OpenPerceptionPipeline:
    """Factory creating synthetic local pipeline or remote GPU GroundingDINO+SAM2+AnyGrasp."""
    if mode == "synthetic":
        if scene is None:
            scene = SyntheticRGBDScene()
        det_seg = SyntheticOpenVocabDetectorAndSegmentor(scene)
        return OpenPerceptionPipeline(
            camera_provider=scene,
            detector=det_seg,
            segmentor=det_seg,
            affordance_predictor=GeometricAffordancePredictor(),
            q_provider=q_provider,
            scene_meta=scene,
        )
    if mode == "gpu_open_vocab":
        detector = GroundingDINODetector()
        segmentor = SAM2Segmentor()
        predictor = AnyGraspPredictor()
        if scene is None:
            raise ValueError("A live CameraObservationProvider/scene is required for gpu_open_vocab.")
        return OpenPerceptionPipeline(
            camera_provider=scene,
            detector=detector,
            segmentor=segmentor,
            affordance_predictor=predictor,
            q_provider=q_provider,
        )
    raise ValueError(f"Unsupported perception mode: {mode!r}")
