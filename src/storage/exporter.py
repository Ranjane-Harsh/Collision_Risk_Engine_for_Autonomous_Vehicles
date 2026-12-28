"""
Multimodal Dataset Exporter for DriveGuard 3D.
Serializes each processed driving frame into synchronized, ML-ready modalities:
  1. frames/frame_XXXXXX.jpg              - Resized RGB camera image
  2. annotated/frame_XXXXXX_annotated.jpg - Visual overlay with masks/risk badges
  3. masks/frame_XXXXXX_mask.png          - Color-coded composite silhouette stencil
  4. depth/frame_XXXXXX_depth.npy         - Float32 metric depth array (meters)
  5. metadata/frame_XXXXXX.json           - Clean per-frame JSON metadata bundle
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from src.cognitive.vlm_reasoner import CognitiveAssessment
from src.dynamics.tracker_3d import TrackedKinematics
from src.perception.detector import DetectionResult, PerceptionEngine
from src.risk.collision_engine import CollisionRiskAssessment


class DatasetExporter:
    """
    Manages structured multimodal file persistence on disk with strict
    per-frame JSON schema serialization (no SQLite or Parquet overhead).
    """

    def __init__(
        self,
        output_root: str = "dataset_output",
        save_annotated_jpeg: bool = True,
        save_mask_png: bool = True,
        save_depth_npy: bool = True,
        jpeg_quality: int = 95,
    ):
        """
        Initializes output directory scaffolding and export toggles.

        Args:
            output_root: Root directory where dataset modalities will be written.
            save_annotated_jpeg: Whether to export risk-annotated JPEGs.
            save_mask_png: Whether to export composite color-coded segmentation PNG stencils.
            save_depth_npy: Whether to export float32 metric depth .npy arrays.
            jpeg_quality: JPEG compression quality [0, 100].
        """
        self.root = Path(output_root)
        self.save_annotated_jpeg = bool(save_annotated_jpeg)
        self.save_mask_png = bool(save_mask_png)
        self.save_depth_npy = bool(save_depth_npy)
        self.jpeg_quality = int(jpeg_quality)

        # Define and create modality subdirectories
        self.frames_dir = self.root / "frames"
        self.annotated_dir = self.root / "annotated"
        self.masks_dir = self.root / "masks"
        self.depth_dir = self.root / "depth"
        self.meta_dir = self.root / "metadata"

        dirs_to_create = [self.frames_dir, self.meta_dir]
        if self.save_annotated_jpeg:
            dirs_to_create.append(self.annotated_dir)
        if self.save_mask_png:
            dirs_to_create.append(self.masks_dir)
        if self.save_depth_npy:
            dirs_to_create.append(self.depth_dir)

        for d in dirs_to_create:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DatasetExporter":
        """
        Factory constructor instantiating DatasetExporter directly from config.yaml.

        Args:
            config: Parsed YAML configuration dictionary containing a 'storage' section.

        Returns:
            Configured DatasetExporter instance.
        """
        s_cfg = config.get("storage", {})
        return cls(
            output_root=str(s_cfg.get("output_root", "dataset_output")),
            save_annotated_jpeg=bool(s_cfg.get("save_annotated_jpeg", True)),
            save_mask_png=bool(s_cfg.get("save_mask_png", True)),
            save_depth_npy=bool(s_cfg.get("save_depth_npy", True)),
            jpeg_quality=int(s_cfg.get("jpeg_quality", 95)),
        )

    @staticmethod
    def build_composite_mask(
        detections: List[DetectionResult],
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Creates a composite color-coded segmentation mask PNG on a black background.
        Each detected obstacle silhouette is painted using its deterministic class color
        from PerceptionEngine.CLASS_COLORS_BGR.

        Args:
            detections: List of Phase 2 DetectionResult instances containing binary masks.
            frame_shape: (height, width) tuple matching the frame resolution.

        Returns:
            (H, W, 3) uint8 BGR composite mask image ready to save via cv2.imwrite.
        """
        h, w = frame_shape[:2]
        composite_bgr = np.zeros((h, w, 3), dtype=np.uint8)

        # Paint larger/farther detections first or iterate sequentially to fill object silhouettes
        for det in detections:
            if det.mask_binary is None:
                continue
            color_bgr = PerceptionEngine.CLASS_COLORS_BGR.get(det.class_id, (200, 200, 200))
            composite_bgr[det.mask_binary] = color_bgr

        return composite_bgr

    @staticmethod
    def _serialize_objects(
        detections: List[DetectionResult],
        kinematics: List[TrackedKinematics],
        assessments: List[CollisionRiskAssessment],
    ) -> List[Dict[str, Any]]:
        """
        Joins 2D detections, 3D kinematics, and ISO 15623 risk metrics per object into
        clean, strict RFC 8259 JSON-compliant dictionaries (converting Inf -> None).

        Args:
            detections: List of Phase 2 DetectionResult instances.
            kinematics: List of Phase 5 TrackedKinematics instances.
            assessments: List of Phase 5 CollisionRiskAssessment instances.

        Returns:
            List of serialized per-object telemetry dictionaries sorted by risk priority.
        """
        # Index 2D detections and kinematics by track_id for O(1) lookup
        det_by_id: Dict[int, DetectionResult] = {
            d.track_id: d for d in detections if d.track_id >= 0
        }
        kin_by_id: Dict[int, TrackedKinematics] = {
            k.track_id: k for k in kinematics if k.track_id >= 0
        }

        serialized: List[Dict[str, Any]] = []

        # Iterate over priority-sorted risk assessments so highest threats appear first in JSON
        for risk in assessments:
            tid = risk.track_id
            kin = kin_by_id.get(tid)
            det = det_by_id.get(tid)

            # Fallback match when an object was untracked (track_id == -1)
            if kin is None:
                kin = next((k for k in kinematics if k.track_id == tid and k.class_id == risk.class_id), None)
            if det is None:
                det = next((d for d in detections if d.track_id == tid and d.class_id == risk.class_id), None)

            # Convert Inf TTC to JSON null (None) for strict cross-platform JSON compatibility
            ttc_clean = float(risk.ttc_seconds) if np.isfinite(risk.ttc_seconds) else None

            obj_dict: Dict[str, Any] = {
                "track_id": int(tid),
                "class_id": int(risk.class_id),
                "class_name": str(risk.class_name),
                "bbox_xyxy": [int(v) for v in det.bbox_xyxy.tolist()] if det is not None else None,
                "centroid_xy": [int(v) for v in det.centroid_xy] if det is not None else None,
                "detection_confidence": round(float(det.confidence), 3) if det is not None else None,
                "geometry_3d": {
                    "lateral_x_m": float(risk.lateral_x_m),
                    "vertical_y_m": round(float(kin.geometry_3d.vertical_y_m), 2) if kin is not None else None,
                    "longitudinal_z_m": float(risk.distance_z_m),
                    "euclidean_distance_m": float(risk.euclidean_distance_m),
                    "dimensions_w_h_l_m": (
                        [round(float(v), 2) for v in kin.geometry_3d.dimensions_3d.tolist()]
                        if kin is not None else None
                    ),
                    "depth_confidence": float(risk.depth_confidence),
                },
                "kinematics": {
                    "v_rel_m_s": float(risk.v_rel_m_s),
                    "v_lat_m_s": float(risk.v_lat_m_s),
                    "motion_state": str(kin.motion_state) if kin is not None else "UNKNOWN",
                    "history_len": int(kin.history_len) if kin is not None else 1,
                },
                "iso_risk": {
                    "ttc_seconds": ttc_clean,
                    "time_to_lane_entry_s": risk.time_to_lane_entry_s,
                    "corridor_zone": str(risk.corridor_zone),
                    "in_primary_corridor": bool(risk.in_primary_corridor),
                    "in_lateral_zone": bool(risk.in_lateral_zone),
                    "is_cutting_in": bool(risk.is_cutting_in),
                    "low_confidence_flag": bool(risk.low_confidence_flag),
                    "risk_level": str(risk.risk_level),
                    "risk_reason": str(risk.risk_reason),
                },
            }
            serialized.append(obj_dict)

        return serialized

    def export_frame(
        self,
        frame_idx: int,
        timestamp_ms: float,
        raw_bgr: np.ndarray,
        K: np.ndarray,
        detections: List[DetectionResult],
        kinematics: List[TrackedKinematics],
        assessments: List[CollisionRiskAssessment],
        risk_summary: Dict[str, Any],
        cognitive_assessment: CognitiveAssessment,
        depth_meters: Optional[np.ndarray] = None,
        annotated_bgr: Optional[np.ndarray] = None,
        sample_token: str = "",
    ) -> Path:
        """
        Exports all enabled modalities for a single processed frame and writes its
        clean per-frame JSON metadata bundle.

        Args:
            frame_idx: Sequential processed frame index.
            timestamp_ms: Frame timestamp in milliseconds.
            raw_bgr: Resized raw BGR camera frame.
            K: (3, 3) scaled camera intrinsic matrix matching raw_bgr dimensions.
            detections: Phase 2 DetectionResult list.
            kinematics: Phase 5 TrackedKinematics list.
            assessments: Phase 5 priority-sorted CollisionRiskAssessment list.
            risk_summary: Aggregated frame risk summary dictionary.
            cognitive_assessment: Phase 6 CognitiveAssessment Pydantic model.
            depth_meters: Optional (H, W) float32 metric depth array from Phase 3.
            annotated_bgr: Optional pre-rendered annotated frame; defaults to raw_bgr if omitted.
            sample_token: Optional nuScenes sample token for linking back to ground-truth LiDAR.

        Returns:
            Path to the written per-frame metadata JSON file.
        """
        stem = f"frame_{frame_idx:06d}"
        h, w = raw_bgr.shape[:2]
        file_refs: Dict[str, Optional[str]] = {
            "raw_image": None,
            "annotated_image": None,
            "mask_png": None,
            "depth_npy": None,
        }

        # 1. Save Raw Camera Frame JPEG
        raw_path = self.frames_dir / f"{stem}.jpg"
        cv2.imwrite(str(raw_path), raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        file_refs["raw_image"] = raw_path.relative_to(self.root).as_posix()

        # 2. Save Annotated Frame JPEG (if enabled)
        if self.save_annotated_jpeg:
            img_to_save = annotated_bgr if annotated_bgr is not None else raw_bgr
            ann_path = self.annotated_dir / f"{stem}_annotated.jpg"
            cv2.imwrite(str(ann_path), img_to_save, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            file_refs["annotated_image"] = ann_path.relative_to(self.root).as_posix()

        # 3. Save Composite Color-Coded Instance Mask PNG (if enabled)
        if self.save_mask_png:
            mask_bgr = self.build_composite_mask(detections, (h, w))
            mask_path = self.masks_dir / f"{stem}_mask.png"
            cv2.imwrite(str(mask_path), mask_bgr)
            file_refs["mask_png"] = mask_path.relative_to(self.root).as_posix()

        # 4. Save Dense Metric Depth Float32 NPY Array (if enabled and provided)
        if self.save_depth_npy and depth_meters is not None:
            depth_path = self.depth_dir / f"{stem}_depth.npy"
            np.save(str(depth_path), depth_meters.astype(np.float32))
            file_refs["depth_npy"] = depth_path.relative_to(self.root).as_posix()

        # 5. Clean any Infinity inside risk_summary (e.g., min_ttc_s)
        clean_summary = dict(risk_summary)
        min_ttc = clean_summary.get("min_ttc_s")
        if min_ttc is not None and not np.isfinite(min_ttc):
            clean_summary["min_ttc_s"] = None

        # 6. Assemble and write per-frame JSON metadata bundle
        metadata_bundle: Dict[str, Any] = {
            "frame_idx": int(frame_idx),
            "timestamp_ms": round(float(timestamp_ms), 2),
            "sample_token": str(sample_token),
            "image_resolution": {"width": int(w), "height": int(h)},
            "camera_intrinsics_K": np.round(K.astype(np.float64), 4).tolist(),
            "num_detected_objects": len(assessments),
            "risk_summary": clean_summary,
            "cognitive_assessment": cognitive_assessment.model_dump(),
            "objects": self._serialize_objects(detections, kinematics, assessments),
            "files": file_refs,
        }

        meta_path = self.meta_dir / f"{stem}.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata_bundle, f, indent=2)

        return meta_path

    def get_export_stats(self) -> Dict[str, int]:
        """
        Counts exported files per modality directory on disk for summary reporting.

        Returns:
            Dictionary mapping modality name to file count.
        """
        return {
            "frames": len(list(self.frames_dir.glob("*.jpg"))) if self.frames_dir.exists() else 0,
            "annotated": len(list(self.annotated_dir.glob("*.jpg"))) if self.annotated_dir.exists() else 0,
            "masks": len(list(self.masks_dir.glob("*.png"))) if self.masks_dir.exists() else 0,
            "depth": len(list(self.depth_dir.glob("*.npy"))) if self.depth_dir.exists() else 0,
            "metadata": len(list(self.meta_dir.glob("*.json"))) if self.meta_dir.exists() else 0,
        }
