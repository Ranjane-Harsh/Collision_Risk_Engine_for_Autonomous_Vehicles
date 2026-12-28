"""
Multimodal Dataset Storage & Serialization module for DriveGuard 3D.
Exports synchronized raw images, annotated overlays, composite mask PNGs, metric depth NPYs,
and clean per-frame JSON metadata bundles.
"""
from .exporter import DatasetExporter

__all__ = ["DatasetExporter"]
