"""
3D Trajectory & Kinematics Tracker for DriveGuard 3D.
Maintains rolling 3D spatial buffers per ByteTrack ID and computes smoothed sensor-frame
closing speed (v_rel) and lateral speed (v_lat) using closed-form OLS linear regression.
"""
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Set
import numpy as np
from src.geometry.unprojector import Object3DGeometry


@dataclass
class TrackPoint:
    """Single timestamped 3D observation stored in an object's rolling trajectory deque."""
    timestamp_s: float  # Observation timestamp in seconds
    x_m: float          # Lateral position X in meters (+right, -left)
    y_m: float          # Vertical position Y in meters (+down, -up)
    z_m: float          # Longitudinal forward distance Z in meters


@dataclass
class TrackedKinematics:
    """
    Kinematic motion state of a 3D-tracked obstacle in the camera sensor frame.
    Combines spatial 3D geometry with temporal velocities and a high-level motion label.
    """
    track_id: int                   # Persistent ByteTrack ID (-1 if untracked)
    class_id: int                   # COCO class integer ID
    class_name: str                 # Class label (e.g., 'car', 'person')
    geometry_3d: Object3DGeometry   # Latest 3D spatial geometry from Phase 4
    v_rel_m_s: float                # Closing speed (+approaching, -receding) in m/s
    v_lat_m_s: float                # Lateral speed (+moving right, -moving left) in m/s
    motion_state: str               # "CLOSING_FAST", "CLOSING", "RECEDING", "LATERAL_APPROACH", etc.
    history_len: int                # Number of observations currently in rolling window


class Tracker3D:
    """
    Tracks 3D object positions over a rolling temporal window and derives
    noise-resilient relative velocities via Ordinary Least Squares (OLS) regression.
    """

    def __init__(
        self,
        history_k: int = 5,
        max_disappeared: int = 15,
        closing_deadband_m_s: float = 0.25,
        fast_closing_threshold_m_s: float = 4.0,
        lateral_threshold_m_s: float = 0.5,
    ):
        """
        Initializes the 3D temporal kinematics tracker and track memory buffers.

        Args:
            history_k: Maximum number of recent frames stored per track ID (rolling window).
            max_disappeared: Frames to retain a missing track before purging it from memory.
            closing_deadband_m_s: Noise deadband around 0 m/s for classifying stationary gaps.
            fast_closing_threshold_m_s: Closing speed threshold for "CLOSING_FAST".
            lateral_threshold_m_s: Lateral speed threshold for detecting active lateral drift.
        """
        self.history_k = max(2, int(history_k))
        self.max_disappeared = int(max_disappeared)
        self.closing_deadband = float(closing_deadband_m_s)
        self.fast_closing_thresh = float(fast_closing_threshold_m_s)
        self.lateral_thresh = float(lateral_threshold_m_s)

        # Maps track_id -> rolling deque of TrackPoint observations
        self.history: Dict[int, Deque[TrackPoint]] = {}
        # Maps track_id -> consecutive frames since the object was last detected
        self.disappeared: Dict[int, int] = {}

    def _compute_ols_slope(self, timestamps: np.ndarray, values: np.ndarray) -> float:
        """
        Computes the Ordinary Least Squares (OLS) linear regression slope dv/dt
        over a sequence of timestamped scalar coordinates.

        Math: slope = sum((t - mean_t) * (v - mean_v)) / sum((t - mean_t)^2)

        Args:
            timestamps: 1D array of observation timestamps in seconds.
            values: 1D array of spatial positions (X or Z) in meters.

        Returns:
            Estimated rate of change in m/s (returns 0.0 if < 2 points or zero time variance).
        """
        # At least two temporal samples are required to estimate a rate of change
        if len(timestamps) < 2:
            return 0.0

        # Shift timestamps relative to the first sample for floating-point numerical stability
        t_rel = timestamps - timestamps[0]
        t_mean = np.mean(t_rel)
        v_mean = np.mean(values)

        t_diff = t_rel - t_mean
        denom = float(np.sum(t_diff ** 2))

        # Guard against identical timestamps (prevents division by zero)
        if denom < 1e-9:
            return 0.0

        # Closed-form OLS slope: covariance(t, v) / variance(t)
        numer = float(np.sum(t_diff * (values - v_mean)))
        return numer / denom

    def _classify_motion_state(
        self,
        x_m: float,
        v_rel_m_s: float,
        v_lat_m_s: float,
        history_len: int,
    ) -> str:
        """
        Categorizes an obstacle's instantaneous behavioral state from its 3D velocities.

        Args:
            x_m: Current lateral offset X in meters (+right, -left).
            v_rel_m_s: Longitudinal closing velocity (+closing, -receding) in m/s.
            v_lat_m_s: Lateral velocity (+right, -left) in m/s.
            history_len: Number of frames observed so far for this track.

        Returns:
            Descriptive motion state string (e.g., "CLOSING_FAST", "LATERAL_APPROACH").
        """
        # Cannot infer motion direction on the very first observation of a new track
        if history_len < 2:
            return "INITIALIZING"

        # Check if an off-center object is actively moving laterally toward the center lane (X=0)
        moving_toward_center = (
            (x_m > 1.0 and v_lat_m_s < -self.lateral_thresh)
            or (x_m < -1.0 and v_lat_m_s > self.lateral_thresh)
        )

        if moving_toward_center:
            return "LATERAL_APPROACH"
        if v_rel_m_s >= self.fast_closing_thresh:
            return "CLOSING_FAST"
        if v_rel_m_s > self.closing_deadband:
            return "CLOSING"
        if v_rel_m_s < -self.closing_deadband:
            return "RECEDING"
        return "STATIONARY_RELATIVE"

    def update_object(
        self,
        obj_3d: Object3DGeometry,
        timestamp_ms: float,
    ) -> TrackedKinematics:
        """
        Appends a new 3D observation for a single object and computes smoothed velocities.
        Untracked detections (track_id < 0) are isolated so they do not pollute history.

        Args:
            obj_3d: Phase 4 Object3DGeometry instance containing centroid (X, Y, Z).
            timestamp_ms: Current frame timestamp in milliseconds.

        Returns:
            TrackedKinematics containing smoothed closing speed, lateral speed, and motion state.
        """
        tid = obj_3d.track_id

        # Untracked detections share ID -1 and cannot be differentiated across frames safely
        if tid < 0:
            return TrackedKinematics(
                track_id=tid,
                class_id=obj_3d.class_id,
                class_name=obj_3d.class_name,
                geometry_3d=obj_3d,
                v_rel_m_s=0.0,
                v_lat_m_s=0.0,
                motion_state="UNTRACKED",
                history_len=1,
            )

        # Initialize rolling buffer for newly observed track ID
        if tid not in self.history:
            self.history[tid] = deque(maxlen=self.history_k)

        t_sec = float(timestamp_ms) / 1000.0
        obs = TrackPoint(
            timestamp_s=t_sec,
            x_m=obj_3d.lateral_x_m,
            y_m=obj_3d.vertical_y_m,
            z_m=obj_3d.longitudinal_z_m,
        )

        # Guard against out-of-order or duplicate timestamps by nudging +1ms
        if len(self.history[tid]) > 0 and t_sec <= self.history[tid][-1].timestamp_s:
            t_sec = self.history[tid][-1].timestamp_s + 1e-3
            obs.timestamp_s = t_sec

        # Append latest observation and reset missed-frame counter
        self.history[tid].append(obs)
        self.disappeared[tid] = 0

        hist = list(self.history[tid])
        n = len(hist)

        # Compute smoothed closing and lateral velocities when >= 2 samples exist
        if n >= 2:
            t_arr = np.array([p.timestamp_s for p in hist], dtype=np.float64)
            z_arr = np.array([p.z_m for p in hist], dtype=np.float64)
            x_arr = np.array([p.x_m for p in hist], dtype=np.float64)

            # Closing velocity is the negative slope of distance Z over time (-dZ/dt)
            dz_dt = self._compute_ols_slope(t_arr, z_arr)
            dx_dt = self._compute_ols_slope(t_arr, x_arr)

            v_rel = float(-dz_dt)
            v_lat = float(dx_dt)
        else:
            v_rel = 0.0
            v_lat = 0.0

        motion_state = self._classify_motion_state(
            x_m=obj_3d.lateral_x_m,
            v_rel_m_s=v_rel,
            v_lat_m_s=v_lat,
            history_len=n,
        )

        return TrackedKinematics(
            track_id=tid,
            class_id=obj_3d.class_id,
            class_name=obj_3d.class_name,
            geometry_3d=obj_3d,
            v_rel_m_s=round(v_rel, 3),
            v_lat_m_s=round(v_lat, 3),
            motion_state=motion_state,
            history_len=n,
        )

    def update_frame(
        self,
        objects_3d: List[Object3DGeometry],
        timestamp_ms: float,
    ) -> List[TrackedKinematics]:
        """
        Updates kinematics for all unprojected 3D obstacles in the current frame
        and automatically prunes stale tracks that have disappeared.

        Args:
            objects_3d: List of Object3DGeometry instances for the frame.
            timestamp_ms: Frame timestamp in milliseconds.

        Returns:
            List of TrackedKinematics instances for all current obstacles.
        """
        kinematics_list: List[TrackedKinematics] = []
        active_ids: Set[int] = set()

        # Update each object's rolling trajectory history
        for obj in objects_3d:
            kin = self.update_object(obj, timestamp_ms=timestamp_ms)
            kinematics_list.append(kin)
            if obj.track_id >= 0:
                active_ids.add(obj.track_id)

        # Clean up memory for tracks absent in the current frame
        self.prune_stale(active_ids)
        return kinematics_list

    def prune_stale(self, active_track_ids: Set[int]) -> int:
        """
        Increments disappearance counters for tracks missing in the current frame
        and deletes tracks exceeding max_disappeared frames to prevent memory leaks.

        Args:
            active_track_ids: Set of valid track IDs observed in the current frame.

        Returns:
            Number of expired tracks purged from memory.
        """
        purged_count = 0
        for tid in list(self.history.keys()):
            if tid not in active_track_ids:
                self.disappeared[tid] = self.disappeared.get(tid, 0) + 1
                if self.disappeared[tid] > self.max_disappeared:
                    del self.history[tid]
                    self.disappeared.pop(tid, None)
                    purged_count += 1
        return purged_count

    def reset(self) -> None:
        """Clears all active trajectory buffers (call when switching between video scenes)."""
        self.history.clear()
        self.disappeared.clear()
