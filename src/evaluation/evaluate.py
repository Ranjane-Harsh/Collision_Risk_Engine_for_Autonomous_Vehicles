"""
Ground-Truth Evaluation Engine for DriveGuard 3D (Pillars 1 & 3).

Evaluates monocular 3D predictions exported by Phase 6 against nuScenes LiDAR
ground truth across two core engineering pillars:
  - Pillar 1 (3D Localization & Depth): mATE, Longitudinal/Lateral MAE, AbsRel, RMSE
  - Pillar 3 (Collision Warning Reliability): Critical Recall, Precision, F1, False Alarm Rate, Lead Time
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def map_nuscenes_category(category_name: str) -> str:
    """
    Maps fine-grained nuScenes hierarchical annotation categories into COCO
    road-user class names used by YOLO11x-seg.

    Args:
        category_name: Raw nuScenes category string (e.g., 'human.pedestrian.adult').

    Returns:
        Mapped COCO class string ('person', 'car', 'truck', 'bus', 'bicycle', 'motorcycle').
    """
    cat = category_name.lower()
    if cat.startswith("human.pedestrian"):
        return "person"
    if cat.startswith("vehicle.car"):
        return "car"
    if cat.startswith("vehicle.truck"):
        return "truck"
    if cat.startswith("vehicle.bus"):
        return "bus"
    if cat.startswith("vehicle.bicycle"):
        return "bicycle"
    if cat.startswith("vehicle.motorcycle"):
        return "motorcycle"
    if cat.startswith("vehicle.construction") or cat.startswith("vehicle.trailer"):
        return "truck"
    return cat.split(".")[-1]


@dataclass
class GroundTruthObject:
    """Single ground-truth 3D obstacle transformed into the CAM_FRONT camera coordinate frame."""
    instance_token: str          # Persistent nuScenes object instance ID across frames
    class_name: str              # Mapped road-user class name
    centroid_3d: np.ndarray      # (3,) [X, Y, Z] meters in CAM_FRONT (+X right, +Y down, +Z forward)
    lateral_x_m: float           # Ground-truth lateral offset X (meters)
    vertical_y_m: float          # Ground-truth vertical offset Y (meters)
    longitudinal_z_m: float      # Ground-truth forward distance Z (meters)
    v_rel_m_s: float = 0.0       # Sensor-frame closing speed (+closing, -receding) in m/s


@dataclass
class GroundTruthFrame:
    """Container holding all ground-truth LiDAR boxes and projected points for a single camera frame."""
    sample_token: str
    frame_idx: int
    timestamp_ms: float
    objects: List[GroundTruthObject] = field(default_factory=list)
    lidar_uv: Optional[np.ndarray] = None         # (N, 2) projected pixel coords [u, v] at target size
    lidar_depths_m: Optional[np.ndarray] = None   # (N,) ground-truth LiDAR depth Z in meters


@dataclass
class Pillar1Metrics:
    """Pillar 1: 3D Spatial Localization and Metric Depth Accuracy metrics."""
    num_matched_objects: int
    num_pred_objects: int
    num_gt_objects: int
    mate_m: Optional[float]                 # Mean Translation Error (3D Euclidean, meters)
    mae_longitudinal_z_m: Optional[float]   # Mean Absolute Forward Distance Error |Z_pred - Z_gt|
    mae_lateral_x_m: Optional[float]        # Mean Absolute Lateral Offset Error |X_pred - X_gt|
    object_abs_rel: Optional[float]         # Object-level Absolute Relative Depth Error |Z - Z*| / Z*
    dense_depth_abs_rel: Optional[float]    # Pixel-level AbsRel against projected LiDAR points
    dense_depth_rmse_m: Optional[float]     # Pixel-level RMSE (meters) against projected LiDAR points
    detection_recall_pct: float             # Percentage of visible GT objects matched within threshold


@dataclass
class Pillar3Metrics:
    """Pillar 3: ISO 15623 Collision Warning Reliability & Edge-Case Detection metrics."""
    total_frames: int
    gt_critical_frames: int
    pred_critical_frames: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    critical_recall_pct: Optional[float]    # TP / (TP + FN) * 100
    critical_precision_pct: Optional[float] # TP / (TP + FP) * 100
    f1_score_pct: Optional[float]           # Harmonic mean of Precision and Recall
    false_alarm_rate_pct: Optional[float]   # FP / (FP + TN) * 100
    mean_lead_time_s: Optional[float]       # Average early warning time before critical peak


@dataclass
class EvaluationReport:
    """Complete Pillars 1 & 3 evaluation summary with serialization helpers."""
    pillar_1: Pillar1Metrics
    pillar_3: Pillar3Metrics
    match_threshold_m: float

    def to_dict(self) -> Dict[str, Any]:
        """Converts nested evaluation dataclasses into a JSON-serializable dictionary."""
        return {
            "match_threshold_m": self.match_threshold_m,
            "pillar_1_3d_localization": asdict(self.pillar_1),
            "pillar_3_collision_reliability": asdict(self.pillar_3),
        }

    def save_report(self, output_path: str) -> Path:
        """
        Writes the structured evaluation report to disk as formatted JSON.

        Args:
            output_path: Destination file path for the JSON report.

        Returns:
            Resolved Path object of the saved file.
        """
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p


class NuScenesGroundTruthExtractor:
    """
    Extracts ground-truth 3D boxes and projected LiDAR depth clouds directly from
    nuScenes annotations, transforming them into the CAM_FRONT camera frame.
    """

    VALID_PREFIXES = (
        "human.pedestrian",
        "vehicle.car",
        "vehicle.truck",
        "vehicle.bus",
        "vehicle.bicycle",
        "vehicle.motorcycle",
        "vehicle.construction",
        "vehicle.trailer",
    )

    def __init__(
        self,
        dataroot: str = "data/nuscenes",
        version: str = "v1.0-mini",
        camera_channel: str = "CAM_FRONT",
        lidar_channel: str = "LIDAR_TOP",
    ):
        """
        Initializes connection to the nuScenes dataset via nuscenes-devkit.

        Args:
            dataroot: Root folder containing the nuScenes dataset.
            version: Dataset split/version ('v1.0-mini' or 'v1.0-trainval').
            camera_channel: Camera sensor key (default: 'CAM_FRONT').
            lidar_channel: LiDAR sensor key (default: 'LIDAR_TOP').
        """
        from nuscenes.nuscenes import NuScenes, NuScenesExplorer

        self.dataroot = Path(dataroot)
        self.version = version
        self.camera_channel = camera_channel
        self.lidar_channel = lidar_channel
        self.nusc = NuScenes(version=version, dataroot=str(self.dataroot), verbose=False)
        self.explorer = NuScenesExplorer(self.nusc)

    def extract_frame_ground_truth(
        self,
        sample_token: str,
        frame_idx: int = 0,
        target_size: Tuple[int, int] = (800, 450),
        prev_track_z: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> GroundTruthFrame:
        """
        Loads CAM_FRONT 3D ground-truth boxes and projects LIDAR_TOP points onto the
        scaled target image dimensions for a given nuScenes sample token.

        Args:
            sample_token: Unique nuScenes sample identifier stored in metadata JSON.
            frame_idx: Sequential frame index.
            target_size: (target_width, target_height) used by Phase 1-6 pipeline.
            prev_track_z: Mutable dict {instance_token: (timestamp_s, prev_z_m)} for
                          computing ground-truth sensor-frame closing velocity.

        Returns:
            Populated GroundTruthFrame instance in CAM_FRONT coordinates.
        """
        from nuscenes.utils.geometry_utils import BoxVisibility

        sample = self.nusc.get("sample", sample_token)
        cam_token = sample["data"][self.camera_channel]
        cam_record = self.nusc.get("sample_data", cam_token)
        timestamp_ms = float(cam_record["timestamp"] / 1000.0)
        timestamp_s = timestamp_ms / 1000.0

        # 1. Extract visible boxes transformed directly into CAM_FRONT frame (+X right, +Y down, +Z forward)
        _, boxes, _ = self.nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)

        gt_objects: List[GroundTruthObject] = []
        for box in boxes:
            # Skip static props/debris (traffic cones, barriers) outside target road-user classes
            if not any(box.name.startswith(pref) for pref in self.VALID_PREFIXES):
                continue

            ann = self.nusc.get("sample_annotation", box.token)
            inst_token = ann["instance_token"]
            x_gt, y_gt, z_gt = float(box.center[0]), float(box.center[1]), float(box.center[2])

            # Ignore spurious points behind the camera plane
            if z_gt <= 0.3:
                continue

            # Derive ground-truth sensor-frame closing speed (-dZ/dt) from consecutive frames
            v_rel_gt = 0.0
            if prev_track_z is not None:
                if inst_token in prev_track_z:
                    prev_t, prev_z = prev_track_z[inst_token]
                    dt = timestamp_s - prev_t
                    if dt > 1e-3:
                        v_rel_gt = (prev_z - z_gt) / dt
                prev_track_z[inst_token] = (timestamp_s, z_gt)

            gt_objects.append(
                GroundTruthObject(
                    instance_token=inst_token,
                    class_name=map_nuscenes_category(box.name),
                    centroid_3d=np.array([x_gt, y_gt, z_gt], dtype=np.float32),
                    lateral_x_m=x_gt,
                    vertical_y_m=y_gt,
                    longitudinal_z_m=z_gt,
                    v_rel_m_s=float(v_rel_gt),
                )
            )

        # 2. Project LIDAR_TOP point cloud onto CAM_FRONT pixels and scale to target_size
        lidar_uv = None
        lidar_depths = None
        if self.lidar_channel in sample["data"]:
            lidar_token = sample["data"][self.lidar_channel]
            pts_3xN, depths_N, orig_im = self.explorer.map_pointcloud_to_image(
                pointsensor_token=lidar_token,
                camera_token=cam_token,
                min_dist=1.0,
            )
            orig_w, orig_h = orig_im.size
            target_w, target_h = target_size
            scale_x = target_w / float(orig_w)
            scale_y = target_h / float(orig_h)

            u_scaled = pts_3xN[0, :] * scale_x
            v_scaled = pts_3xN[1, :] * scale_y
            lidar_uv = np.column_stack((u_scaled, v_scaled)).astype(np.float32)
            lidar_depths = np.asarray(depths_N, dtype=np.float32)

        return GroundTruthFrame(
            sample_token=sample_token,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            objects=gt_objects,
            lidar_uv=lidar_uv,
            lidar_depths_m=lidar_depths,
        )

    def extract_dataset_ground_truth(
        self,
        sample_tokens: List[str],
        target_size: Tuple[int, int] = (800, 450),
    ) -> Dict[str, GroundTruthFrame]:
        """
        Extracts GroundTruthFrame objects sequentially across an ordered list of
        sample tokens so ground-truth closing velocities accumulate accurately.

        Args:
            sample_tokens: Ordered sequence of nuScenes sample tokens from exported frames.
            target_size: (width, height) resolution matching exported depth arrays.

        Returns:
            Dictionary mapping sample_token -> GroundTruthFrame.
        """
        gt_by_token: Dict[str, GroundTruthFrame] = {}
        prev_track_z: Dict[str, Tuple[float, float]] = {}

        for idx, token in enumerate(sample_tokens):
            if not token:
                continue
            gt_by_token[token] = self.extract_frame_ground_truth(
                sample_token=token,
                frame_idx=idx,
                target_size=target_size,
                prev_track_z=prev_track_z,
            )
        return gt_by_token


class DriveGuardEvaluator:
    """
    Computes Pillar 1 (3D Spatial Localization & Depth Accuracy) and
    Pillar 3 (Collision Warning Reliability) metrics against ground-truth annotations.
    """

    def __init__(
        self,
        match_threshold_m: float = 2.0,
        require_class_match: bool = False,
        primary_half_width_m: float = 1.6,
        immediate_zone_m: float = 5.0,
        horizon_zone_m: float = 35.0,
        ttc_critical_s: float = 1.5,
        min_closing_speed_m_s: float = 0.2,
    ):
        """
        Initializes evaluation gating and ISO 15623 ground-truth hazard labeling criteria.

        Args:
            match_threshold_m: Max 3D Euclidean distance (meters) allowed for a valid prediction-GT match.
            require_class_match: If True, forces matched pairs to share the exact class label.
            primary_half_width_m: Lateral half-width of the ego lane for GT hazard evaluation.
            immediate_zone_m: Immediate bumper proximity distance (meters) defining GT critical frames.
            horizon_zone_m: Maximum look-ahead distance (meters) for GT hazard evaluation.
            ttc_critical_s: ISO 15623 critical TTC threshold (seconds) for GT hazard evaluation.
            min_closing_speed_m_s: Minimum closing speed deadband for GT TTC calculation.
        """
        self.match_threshold_m = float(match_threshold_m)
        self.require_class_match = bool(require_class_match)
        self.primary_half_width_m = float(primary_half_width_m)
        self.immediate_zone_m = float(immediate_zone_m)
        self.horizon_zone_m = float(horizon_zone_m)
        self.ttc_critical_s = float(ttc_critical_s)
        self.min_closing_speed = float(min_closing_speed_m_s)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DriveGuardEvaluator":
        """
        Factory constructor initializing corridor and TTC thresholds directly from config.yaml.

        Args:
            config: Parsed YAML configuration dictionary.

        Returns:
            Configured DriveGuardEvaluator instance.
        """
        c_cfg = config.get("corridor", {})
        r_cfg = config.get("risk", {})
        return cls(
            primary_half_width_m=float(c_cfg.get("primary_half_width_m", 1.6)),
            immediate_zone_m=float(c_cfg.get("immediate_zone_m", 5.0)),
            horizon_zone_m=float(c_cfg.get("horizon_zone_m", 35.0)),
            ttc_critical_s=float(r_cfg.get("ttc_critical_s", 1.5)),
        )

    def hungarian_match_objects(
        self,
        pred_objects: List[Dict[str, Any]],
        gt_objects: List[GroundTruthObject],
    ) -> Tuple[List[Tuple[Dict[str, Any], GroundTruthObject, float]], int, int]:
        """
        Performs optimal 1-to-1 bipartite matching between predicted 3D objects and
        ground-truth 3D LiDAR boxes using the Hungarian algorithm (Jonker-Volgenant).

        Args:
            pred_objects: List of serialized object dicts from Phase 6 metadata JSON.
            gt_objects: List of GroundTruthObject instances in CAM_FRONT coordinates.

        Returns:
            Tuple of:
              - matches: List of (pred_dict, gt_obj, 3d_euclidean_error_m) within gating threshold
              - num_preds: Total predicted objects considered
              - num_gts: Total ground-truth objects considered
        """
        if not pred_objects or not gt_objects:
            return [], len(pred_objects), len(gt_objects)

        m = len(pred_objects)
        n = len(gt_objects)
        cost_matrix = np.full((m, n), 1e6, dtype=np.float64)

        # Populate (M x N) pairwise 3D Euclidean translation error cost matrix
        for i, pred in enumerate(pred_objects):
            g = pred.get("geometry_3d", {})
            px = float(g.get("lateral_x_m", 0.0))
            py = float(g.get("vertical_y_m") or 0.0)
            pz = float(g.get("longitudinal_z_m", 0.0))
            p_vec = np.array([px, py, pz], dtype=np.float64)
            p_cls = str(pred.get("class_name", "")).lower()

            for j, gt in enumerate(gt_objects):
                if self.require_class_match and p_cls != gt.class_name.lower():
                    continue
                dist_3d = float(np.linalg.norm(p_vec - gt.centroid_3d.astype(np.float64)))
                cost_matrix[i, j] = dist_3d

        # Solve global minimum-cost assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matches: List[Tuple[Dict[str, Any], GroundTruthObject, float]] = []
        for r, c in zip(row_ind, col_ind):
            err_3d = float(cost_matrix[r, c])
            # Reject invalid pairings exceeding the spatial gating threshold (e.g. 2.0m)
            if err_3d <= self.match_threshold_m:
                matches.append((pred_objects[r], gt_objects[c], err_3d))

        return matches, m, n

    @staticmethod
    def compute_dense_depth_errors(
        depth_map: np.ndarray,
        lidar_uv: np.ndarray,
        lidar_depths_m: np.ndarray,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Evaluates predicted metric depth map against projected LiDAR ground-truth points.

        Args:
            depth_map: (H, W) float32 predicted metric depth array in meters.
            lidar_uv: (N, 2) array of projected LiDAR [u, v] pixel coordinates.
            lidar_depths_m: (N,) array of ground-truth LiDAR depth Z values in meters.

        Returns:
            Tuple of (abs_rel_error, rmse_meters), or (None, None) if no valid points fall inside frame.
        """
        if depth_map is None or lidar_uv is None or lidar_depths_m is None or len(lidar_depths_m) == 0:
            return None, None

        h, w = depth_map.shape[:2]
        u_int = np.round(lidar_uv[:, 0]).astype(int)
        v_int = np.round(lidar_uv[:, 1]).astype(int)

        # Keep only projected points strictly inside image bounds with valid LiDAR depth
        in_bounds = (
            (u_int >= 0) & (u_int < w)
            & (v_int >= 0) & (v_int < h)
            & np.isfinite(lidar_depths_m)
            & (lidar_depths_m > 0.5)
        )
        if not np.any(in_bounds):
            return None, None

        z_gt = lidar_depths_m[in_bounds].astype(np.float64)
        z_pred = depth_map[v_int[in_bounds], u_int[in_bounds]].astype(np.float64)

        valid_pred = np.isfinite(z_pred) & (z_pred > 0.1)
        if not np.any(valid_pred):
            return None, None

        z_gt = z_gt[valid_pred]
        z_pred = z_pred[valid_pred]

        abs_diff = np.abs(z_pred - z_gt)
        abs_rel = float(np.mean(abs_diff / z_gt))
        rmse = float(np.sqrt(np.mean(abs_diff ** 2)))
        return abs_rel, rmse

    def is_gt_frame_critical(self, gt_frame: GroundTruthFrame) -> bool:
        """
        Determines whether a frame represents a true ground-truth CRITICAL collision hazard
        using physical nuScenes LiDAR positions and ISO 15623 TTC rules.

        Args:
            gt_frame: GroundTruthFrame containing ground-truth CAM_FRONT objects.

        Returns:
            True if any GT obstacle breaches bumper proximity or TTC <= 1.5s inside the primary lane.
        """
        for gt in gt_frame.objects:
            x_gt = abs(gt.lateral_x_m)
            z_gt = gt.longitudinal_z_m

            # Evaluate hazards physically inside the ego vehicle's primary driving lane
            if x_gt <= self.primary_half_width_m and 0.3 <= z_gt <= self.horizon_zone_m:
                # 1. Immediate bumper proximity
                if z_gt <= self.immediate_zone_m and gt.v_rel_m_s >= -0.5:
                    return True
                # 2. ISO 15623 Time-To-Collision critical threshold
                if gt.v_rel_m_s > self.min_closing_speed:
                    ttc_gt = z_gt / gt.v_rel_m_s
                    if ttc_gt <= self.ttc_critical_s:
                        return True
        return False

    @staticmethod
    def compute_alert_lead_times(
        timeline: List[Dict[str, Any]],
        lookback_window_s: float = 3.0,
    ) -> Optional[float]:
        """
        Computes mean early warning lead time (seconds) across contiguous ground-truth
        critical episodes. Measures how early the system emitted at least a WARNING or CRITICAL
        alert prior to the peak (minimum-Z / end) frame of each ground-truth critical episode.

        Args:
            timeline: Ordered list of dicts with keys 'timestamp_s', 'gt_critical', 'pred_level'.
            lookback_window_s: Seconds before episode onset to search for early WARNING alerts.

        Returns:
            Mean lead time in seconds, or None if no ground-truth critical episodes occurred.
        """
        if not timeline:
            return None

        # Group contiguous gt_critical=True segments into distinct hazard episodes
        episodes: List[Tuple[int, int]] = []
        start_idx: Optional[int] = None
        for idx, item in enumerate(timeline):
            if item["gt_critical"] and start_idx is None:
                start_idx = idx
            elif not item["gt_critical"] and start_idx is not None:
                episodes.append((start_idx, idx - 1))
                start_idx = None
        if start_idx is not None:
            episodes.append((start_idx, len(timeline) - 1))

        if not episodes:
            return None

        lead_times: List[float] = []
        for ep_start, ep_end in episodes:
            t_onset = timeline[ep_start]["timestamp_s"]
            t_peak = timeline[ep_end]["timestamp_s"]

            # Search from [t_onset - lookback_window_s] up to t_peak for earliest WARNING/CRITICAL alert
            earliest_alert_t: Optional[float] = None
            for item in timeline:
                if (t_onset - lookback_window_s) <= item["timestamp_s"] <= t_peak:
                    if item["pred_level"] in ("CRITICAL", "WARNING"):
                        earliest_alert_t = item["timestamp_s"]
                        break

            if earliest_alert_t is not None:
                lead_times.append(max(0.0, float(t_peak - earliest_alert_t)))

        return round(float(np.mean(lead_times)), 3) if lead_times else 0.0

    def evaluate_frames(
        self,
        pred_metadata_list: List[Dict[str, Any]],
        gt_frames: Dict[str, GroundTruthFrame],
        depth_maps: Optional[Dict[int, np.ndarray]] = None,
    ) -> EvaluationReport:
        """
        Runs complete Pillar 1 and Pillar 3 evaluation across a list of exported frame metadata dicts.

        Args:
            pred_metadata_list: Chronologically sorted list of Phase 6 metadata JSON dicts.
            gt_frames: Mapping of sample_token -> GroundTruthFrame.
            depth_maps: Optional mapping of frame_idx -> (H, W) float32 depth array for dense LiDAR scoring.

        Returns:
            EvaluationReport encapsulating Pillar 1 and Pillar 3 results.
        """
        translation_errors: List[float] = []
        long_z_errors: List[float] = []
        lat_x_errors: List[float] = []
        obj_abs_rels: List[float] = []
        dense_abs_rels: List[float] = []
        dense_rmses: List[float] = []

        total_preds = 0
        total_gts = 0
        total_matched = 0

        tp = fp = fn = tn = 0
        gt_crit_count = 0
        pred_crit_count = 0
        timeline: List[Dict[str, Any]] = []

        # Sort metadata chronologically by frame index so lead-time episodes are ordered
        sorted_preds = sorted(pred_metadata_list, key=lambda m: m.get("frame_idx", 0))

        for meta in sorted_preds:
            token = str(meta.get("sample_token", ""))
            frame_idx = int(meta.get("frame_idx", 0))
            if token not in gt_frames:
                continue

            gt_frame = gt_frames[token]
            pred_objs = meta.get("objects", [])

            # --- PILLAR 1: 3D Localization & Depth ---
            matches, n_p, n_g = self.hungarian_match_objects(pred_objs, gt_frame.objects)
            total_preds += n_p
            total_gts += n_g
            total_matched += len(matches)

            for pred_obj, gt_obj, err_3d in matches:
                g = pred_obj.get("geometry_3d", {})
                px = float(g.get("lateral_x_m", 0.0))
                pz = float(g.get("longitudinal_z_m", 0.0))

                translation_errors.append(err_3d)
                long_z_errors.append(abs(pz - gt_obj.longitudinal_z_m))
                lat_x_errors.append(abs(px - gt_obj.lateral_x_m))
                obj_abs_rels.append(abs(pz - gt_obj.longitudinal_z_m) / max(gt_obj.longitudinal_z_m, 0.1))

            # Optional dense LiDAR pixel depth scoring
            if depth_maps is not None and frame_idx in depth_maps:
                if gt_frame.lidar_uv is not None and gt_frame.lidar_depths_m is not None:
                    d_abs_rel, d_rmse = self.compute_dense_depth_errors(
                        depth_maps[frame_idx], gt_frame.lidar_uv, gt_frame.lidar_depths_m
                    )
                    if d_abs_rel is not None and d_rmse is not None:
                        dense_abs_rels.append(d_abs_rel)
                        dense_rmses.append(d_rmse)

            # --- PILLAR 3: Collision Warning Reliability ---
            gt_crit = self.is_gt_frame_critical(gt_frame)
            risk_sum = meta.get("risk_summary", {})
            pred_crit = bool(risk_sum.get("is_critical_frame", False))
            pred_level = str(risk_sum.get("highest_risk_level", "SAFE"))

            if gt_crit:
                gt_crit_count += 1
            if pred_crit:
                pred_crit_count += 1

            if pred_crit and gt_crit:
                tp += 1
            elif pred_crit and not gt_crit:
                fp += 1
            elif not pred_crit and gt_crit:
                fn += 1
            else:
                tn += 1

            timeline.append({
                "timestamp_s": float(meta.get("timestamp_ms", frame_idx * 100.0)) / 1000.0,
                "gt_critical": gt_crit,
                "pred_level": pred_level,
            })

        # Compute Pillar 1 summary statistics safely
        det_recall = (total_matched / total_gts * 100.0) if total_gts > 0 else 0.0
        pillar_1 = Pillar1Metrics(
            num_matched_objects=total_matched,
            num_pred_objects=total_preds,
            num_gt_objects=total_gts,
            mate_m=round(float(np.mean(translation_errors)), 3) if translation_errors else None,
            mae_longitudinal_z_m=round(float(np.mean(long_z_errors)), 3) if long_z_errors else None,
            mae_lateral_x_m=round(float(np.mean(lat_x_errors)), 3) if lat_x_errors else None,
            object_abs_rel=round(float(np.mean(obj_abs_rels)), 4) if obj_abs_rels else None,
            dense_depth_abs_rel=round(float(np.mean(dense_abs_rels)), 4) if dense_abs_rels else None,
            dense_depth_rmse_m=round(float(np.mean(dense_rmses)), 3) if dense_rmses else None,
            detection_recall_pct=round(det_recall, 2),
        )

        # Compute Pillar 3 summary statistics safely
        recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else None
        precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else None
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision is not None and recall is not None and (precision + recall) > 0)
            else None
        )
        far = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else None
        lead_time = self.compute_alert_lead_times(timeline)

        pillar_3 = Pillar3Metrics(
            total_frames=len(timeline),
            gt_critical_frames=gt_crit_count,
            pred_critical_frames=pred_crit_count,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            true_negatives=tn,
            critical_recall_pct=round(recall, 2) if recall is not None else None,
            critical_precision_pct=round(precision, 2) if precision is not None else None,
            f1_score_pct=round(f1, 2) if f1 is not None else None,
            false_alarm_rate_pct=round(far, 2) if far is not None else None,
            mean_lead_time_s=lead_time,
        )

        return EvaluationReport(
            pillar_1=pillar_1,
            pillar_3=pillar_3,
            match_threshold_m=self.match_threshold_m,
        )

    def evaluate_from_directory(
        self,
        output_root: str = "dataset_output",
        nusc_dataroot: str = "data/nuscenes",
        version: str = "v1.0-mini",
    ) -> EvaluationReport:
        """
        Loads Phase 6 exported JSON metadata and depth NPY arrays from disk, extracts
        corresponding nuScenes ground truth, runs evaluation, and saves evaluation_report.json.

        Args:
            output_root: Directory generated by Phase 6 DatasetExporter.
            nusc_dataroot: Path to the nuScenes dataset folder.
            version: nuScenes dataset version ('v1.0-mini' or 'v1.0-trainval').

        Returns:
            Completed EvaluationReport.
        """
        root_path = Path(output_root)
        meta_files = sorted((root_path / "metadata").glob("*.json"))
        if not meta_files:
            raise FileNotFoundError(f"No exported metadata JSON files found in '{root_path / 'metadata'}'")

        pred_metadata_list: List[Dict[str, Any]] = []
        depth_maps: Dict[int, np.ndarray] = {}
        sample_tokens: List[str] = []
        target_size = (800, 450)

        for mf in meta_files:
            with open(mf, "r", encoding="utf-8") as f:
                meta = json.load(f)
            pred_metadata_list.append(meta)
            sample_tokens.append(str(meta.get("sample_token", "")))

            res = meta.get("image_resolution", {})
            if res:
                target_size = (int(res.get("width", 800)), int(res.get("height", 450)))

            depth_rel = meta.get("files", {}).get("depth_npy")
            if depth_rel:
                depth_full = root_path / depth_rel
                if depth_full.exists():
                    depth_maps[int(meta["frame_idx"])] = np.load(str(depth_full))

        extractor = NuScenesGroundTruthExtractor(dataroot=nusc_dataroot, version=version)
        gt_frames = extractor.extract_dataset_ground_truth(sample_tokens, target_size=target_size)

        report = self.evaluate_frames(pred_metadata_list, gt_frames, depth_maps=depth_maps)
        report.save_report(str(root_path / "evaluation_report.json"))
        return report

    @staticmethod
    def format_report(report: EvaluationReport) -> str:
        """
        Formats an EvaluationReport into a clean portfolio-ready benchmark summary table.

        Args:
            report: EvaluationReport generated by evaluate_frames().

        Returns:
            Formatted multi-line string ready for CLI display or README tables.
        """
        p1 = report.pillar_1
        p3 = report.pillar_3

        def _fmt(val: Optional[float], unit: str = "") -> str:
            return f"{val}{unit}" if val is not None else "N/A"

        lines = [
            "=" * 68,
            "DRIVEGUARD 3D — EVALUATION REPORT (PILLARS 1 & 3)",
            "=" * 68,
            f"Evaluated Frames: {p3.total_frames} | Match Gate: <= {report.match_threshold_m:.1f}m",
            "",
            "[PILLAR 1] 3D Spatial Localization & Metric Depth Accuracy",
            f"  • Matched Objects (3D):   {p1.num_matched_objects} / {p1.num_gt_objects} GT ({p1.detection_recall_pct:.1f}% Recall)",
            f"  • mATE (3D Translation):  {_fmt(p1.mate_m, ' m')}  (Target: < 0.80 m)",
            f"  • Longitudinal MAE (|Z|): {_fmt(p1.mae_longitudinal_z_m, ' m')}",
            f"  • Lateral MAE (|X|):      {_fmt(p1.mae_lateral_x_m, ' m')}",
            f"  • Object Depth AbsRel:    {_fmt(p1.object_abs_rel)}",
            f"  • Dense LiDAR AbsRel:     {_fmt(p1.dense_depth_abs_rel)}  (Target: < 0.120)",
            f"  • Dense LiDAR RMSE:       {_fmt(p1.dense_depth_rmse_m, ' m')}",
            "",
            "[PILLAR 3] Collision Warning Reliability (ISO 15623)",
            f"  • GT Critical Frames:     {p3.gt_critical_frames} | Pred Critical: {p3.pred_critical_frames}",
            f"  • Confusion Matrix:       TP={p3.true_positives}, FP={p3.false_positives}, FN={p3.false_negatives}, TN={p3.true_negatives}",
            f"  • Critical Recall:        {_fmt(p3.critical_recall_pct, '%')}  (Target: > 90.0%)",
            f"  • Critical Precision:     {_fmt(p3.critical_precision_pct, '%')}",
            f"  • Hazard F1-Score:        {_fmt(p3.f1_score_pct, '%')}",
            f"  • False Alarm Rate (FAR): {_fmt(p3.false_alarm_rate_pct, '%')}  (Target: < 5.0%)",
            f"  • Mean Alert Lead Time:   {_fmt(p3.mean_lead_time_s, ' s')}",
            "=" * 68,
        ]
        return "\n".join(lines)
