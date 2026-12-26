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
   
    timestamp_s: float  
    x_m: float          # Lateral position X in meters (+right, -left)
    y_m: float          # Vertical position Y in meters (+down, -up)
    z_m: float          # Longitudinal forward distance Z in meters


@dataclass
class TrackedKinematics:
    
    track_id: int                   # Persistent ByteTrack ID (-1 if untracked)
    class_id: int                   # COCO class integer ID
    class_name: str                 # Class label (e.g., 'car', 'person')
    geometry_3d: Object3DGeometry   # Latest 3D spatial geometry from Phase 4
    v_rel_m_s: float                # Closing speed (+approaching, -receding) in m/s
    v_lat_m_s: float                # Lateral speed (+moving right, -moving left) in m/s
    motion_state: str               # "CLOSING_FAST", "CLOSING", "RECEDING", "LATERAL_APPROACH", etc.
    history_len: int                # Number of observations currently in rolling window


class Tracker3D:


    def __init__(
        self,
        history_k: int = 5,
        max_disappeared: int = 15,
        closing_deadband_m_s: float = 0.25,
        fast_closing_threshold_m_s: float = 4.0,
        lateral_threshold_m_s: float = 0.5,
    ):
        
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
       
        if len(timestamps) < 2:
            return 0.0

        # Shift timestamps relative to the first sample for numerical stability
        t_rel = timestamps - timestamps[0]
        t_mean = np.mean(t_rel)
        v_mean = np.mean(values)

        t_diff = t_rel - t_mean
        denom = float(np.sum(t_diff ** 2))

        # Guard against identical timestamps (prevents division by zero)
        if denom < 1e-9:
            return 0.0

        numer = float(np.sum(t_diff * (values - v_mean)))
        return numer / denom

    def _classify_motion_state(
        self,
        x_m: float,
        v_rel_m_s: float,
        v_lat_m_s: float,
        history_len: int,
    ) -> str:
       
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
        
        tid = obj_3d.track_id

        # Untracked detections cannot be differentiated across frames safely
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

        
        if tid not in self.history:
            self.history[tid] = deque(maxlen=self.history_k)

        t_sec = float(timestamp_ms) / 1000.0
        obs = TrackPoint(
            timestamp_s=t_sec,
            x_m=obj_3d.lateral_x_m,
            y_m=obj_3d.vertical_y_m,
            z_m=obj_3d.longitudinal_z_m,
        )

        # Guard against out-of-order duplicate timestamps
        if len(self.history[tid]) > 0 and t_sec <= self.history[tid][-1].timestamp_s:
            t_sec = self.history[tid][-1].timestamp_s + 1e-3
            obs.timestamp_s = t_sec

        self.history[tid].append(obs)
        self.disappeared[tid] = 0

        hist = list(self.history[tid])
        n = len(hist)

        if n >= 2:
            t_arr = np.array([p.timestamp_s for p in hist], dtype=np.float64)
            z_arr = np.array([p.z_m for p in hist], dtype=np.float64)
            x_arr = np.array([p.x_m for p in hist], dtype=np.float64)

            # Closing velocity is the negative slope of distance Z over time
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
        
        kinematics_list: List[TrackedKinematics] = []
        active_ids: Set[int] = set()

        for obj in objects_3d:
            kin = self.update_object(obj, timestamp_ms=timestamp_ms)
            kinematics_list.append(kin)
            if obj.track_id >= 0:
                active_ids.add(obj.track_id)

        self.prune_stale(active_ids)
        return kinematics_list

    def prune_stale(self, active_track_ids: Set[int]) -> int:
        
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
        
        self.history.clear()
        self.disappeared.clear()