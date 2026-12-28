"""
Ground-Truth Evaluation Framework (Pillars 1 & 3) for DriveGuard 3D.
Benchmarks 3D spatial localization (mATE, AbsRel, RMSE) and collision warning reliability
(Recall, Precision, F1, False Alarm Rate, Lead Time) against nuScenes LiDAR annotations.
"""
from .evaluate import (
    GroundTruthObject,
    GroundTruthFrame,
    Pillar1Metrics,
    Pillar3Metrics,
    EvaluationReport,
    NuScenesGroundTruthExtractor,
    DriveGuardEvaluator,
    map_nuscenes_category,
)

__all__ = [
    "GroundTruthObject",
    "GroundTruthFrame",
    "Pillar1Metrics",
    "Pillar3Metrics",
    "EvaluationReport",
    "NuScenesGroundTruthExtractor",
    "DriveGuardEvaluator",
    "map_nuscenes_category",
]
