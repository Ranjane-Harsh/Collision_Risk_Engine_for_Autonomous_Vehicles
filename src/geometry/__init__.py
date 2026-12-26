"""
3D Spatial Geometry & Corridor Evaluation module for DriveGuard 3D.
Exposes pinhole back-projection (2D -> 3D) and Two-Zone Metric Corridor checks.
"""
from .unprojector import PointCloudUnprojector, Object3DGeometry
from .corridor import TwoZoneMetricCorridor, CorridorStatus

__all__ = [
    "PointCloudUnprojector",
    "Object3DGeometry",
    "TwoZoneMetricCorridor",
    "CorridorStatus",
]