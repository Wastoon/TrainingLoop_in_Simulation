"""Phase 2 open-vocabulary 3D perception, occlusion diagnostics, and active wrist vision."""

from roboticx_sim_harness.perception.affordance import (
    AffordancePredictor,
    AnyGraspPredictor,
    GeometricAffordancePredictor,
    VLMKeypointAffordancePredictor,
)
from roboticx_sim_harness.perception.detectors import (
    Florence2Detector,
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
from roboticx_sim_harness.perception.pipeline import (
    OpenPerceptionPipeline,
    create_perception_pipeline,
    run_active_vision_refinement,
)
from roboticx_sim_harness.perception.rgbd_types import (
    CameraObservationProvider,
    Detection2D,
    Mask2D,
    RGBDFrame,
)
from roboticx_sim_harness.perception.synthetic_rgbd import (
    SyntheticObject,
    SyntheticRGBDScene,
)

__all__ = [
    "AffordancePredictor",
    "AnyGraspPredictor",
    "CameraObservationProvider",
    "Detection2D",
    "Florence2Detector",
    "GeometricAffordancePredictor",
    "GroundingDINODetector",
    "Mask2D",
    "OpenPerceptionPipeline",
    "OpenVocabDetector2D",
    "RGBDFrame",
    "SAM2Segmentor",
    "Segmentor2D",
    "SyntheticObject",
    "SyntheticOpenVocabDetectorAndSegmentor",
    "SyntheticRGBDScene",
    "VLMKeypointAffordancePredictor",
    "ViewObservation",
    "backproject_mask_to_pelvis",
    "camera_origin_in_pelvis",
    "create_perception_pipeline",
    "diagnose_occlusion_and_uncertainty",
    "estimate_3d_pose_from_single_view",
    "fuse_multiview_observations",
    "run_active_vision_refinement",
]
