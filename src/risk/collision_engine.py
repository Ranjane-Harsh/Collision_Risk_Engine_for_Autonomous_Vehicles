"""
ISO 15623 Physics-Grounded Collision Risk Engine for DriveGuard 3D.
Combines Two-Zone 3D Metric Corridor geometry with Time-To-Collision (TTC)
and Time-To-Lane-Entry (TTLE) cut-in detection to produce CRITICAL / WARNING / SAFE alerts.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from src.dynamics.tracker_3d import TrackedKinematics
from src.geometry.corridor import TwoZoneMetricCorridor, CorridorStatus


@dataclass
class CollisionRiskAssessment:
    """Complete ISO 15623 risk evaluation output for a single tracked obstacle."""
    track_id: int
    class_id: int
    class_name: str
    distance_z_m: float                    # Forward longitudinal distance Z (meters)
    lateral_x_m: float                     # Lateral offset X (meters; +right, -left)
    euclidean_distance_m: float            # Straight-line 3D distance (meters)
    v_rel_m_s: float                       # Relative closing speed (+closing, -opening)
    v_lat_m_s: float                       # Lateral velocity (+right, -left)
    ttc_seconds: float                     # ISO Time-To-Collision (inf if not closing)
    time_to_lane_entry_s: Optional[float]  # Seconds until crossing into primary lane (cut-in)
    corridor_zone: str                     # Two-Zone classification from Phase 4
    in_primary_corridor: bool              # True if inside [-1.6m, +1.6m] primary lane
    in_lateral_zone: bool                  # True if inside (1.6m, 3.5m] lateral turn/cut-in band
    is_cutting_in: bool                    # True if lateral vehicle is actively merging into ego path
    depth_confidence: float                # Epistemic depth certainty [0.0, 1.0]
    low_confidence_flag: bool              # True if depth_confidence < threshold (caution flag)
    risk_level: str                        # "CRITICAL", "WARNING", or "SAFE"
    risk_reason: str                       # Human-readable rationale explaining the alert


class CollisionRiskEngine:
    """
    Evaluates tracked 3D obstacles against ISO 15623 Time-To-Collision (TTC) thresholds
    and Two-Zone Metric Corridor boundaries.
    """

    # Priority mapping used to sort threats from highest danger (0) to lowest (2)
    RISK_PRIORITY: Dict[str, int] = {"CRITICAL": 0, "WARNING": 1, "SAFE": 2}

    def __init__(
        self,
        corridor: Optional[TwoZoneMetricCorridor] = None,
        ttc_critical_s: float = 1.5,
        ttc_warning_s: float = 2.5,
        min_closing_speed_m_s: float = 0.2,
        cutin_lat_speed_m_s: float = 0.5,
        tight_lateral_squeeze_m: float = 0.8,
        min_depth_confidence: float = 0.40,
    ):
        """
        Initializes the ISO 15623 Collision Risk Engine.

        Args:
            corridor: Configured TwoZoneMetricCorridor instance (creates default if None).
            ttc_critical_s: TTC <= threshold triggers CRITICAL alert (ISO AEB regime).
            ttc_warning_s: TTC <= threshold triggers WARNING alert (ISO FCW regime).
            min_closing_speed_m_s: Deadband below which TTC is treated as infinity (avoids division noise).
            cutin_lat_speed_m_s: Minimum lateral speed toward center lane to classify a cut-in.
            tight_lateral_squeeze_m: Clearance outside primary edge considered tight within immediate zone.
            min_depth_confidence: Epistemic confidence cutoff below which low_confidence_flag is set.
        """
        self.corridor = corridor if corridor is not None else TwoZoneMetricCorridor()
        self.ttc_critical_s = float(ttc_critical_s)
        self.ttc_warning_s = float(ttc_warning_s)
        self.min_closing_speed = float(min_closing_speed_m_s)
        self.cutin_lat_speed = float(cutin_lat_speed_m_s)
        self.tight_squeeze_m = float(tight_lateral_squeeze_m)
        self.min_depth_confidence = float(min_depth_confidence)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CollisionRiskEngine":
        """
        Factory constructor building CollisionRiskEngine and its TwoZoneMetricCorridor
        directly from the parsed config.yaml dictionary.

        Args:
            config: Parsed YAML config dictionary containing 'corridor' and 'risk' sections.

        Returns:
            Configured CollisionRiskEngine instance.
        """
        corridor = TwoZoneMetricCorridor.from_config(config)
        r_cfg = config.get("risk", {})
        return cls(
            corridor=corridor,
            ttc_critical_s=float(r_cfg.get("ttc_critical_s", 1.5)),
            ttc_warning_s=float(r_cfg.get("ttc_warning_s", 2.5)),
        )

    def compute_ttc(self, distance_z_m: float, v_rel_m_s: float) -> float:
        """
        Computes ISO 15623 Time-To-Collision (TTC = Z / v_rel).
        Handles negative/zero closing velocity singularities by returning +inf.

        Args:
            distance_z_m: Forward longitudinal separation Z in meters.
            v_rel_m_s: Longitudinal closing velocity in m/s (+closing, -receding).

        Returns:
            Time-To-Collision in seconds, or float('inf') when gap is not closing.
        """
        # Guard against division by zero and negative TTC when obstacle is pulling away
        if v_rel_m_s <= self.min_closing_speed:
            return float("inf")

        safe_z = max(float(distance_z_m), 0.1)
        return round(safe_z / float(v_rel_m_s), 3)

    def detect_cut_in(
        self,
        corridor_status: CorridorStatus,
        v_lat_m_s: float,
    ) -> Tuple[bool, Optional[float]]:
        """
        Detects whether an obstacle inside the Lateral Zone is actively steering
        into the vehicle's primary driving lane, computing Time-To-Lane-Entry (TTLE).

        Args:
            corridor_status: Spatial classification output from TwoZoneMetricCorridor.
            v_lat_m_s: Lateral velocity in m/s (+moving right, -moving left).

        Returns:
            Tuple of (is_cutting_in: bool, time_to_lane_entry_s: Optional[float]).
        """
        # Cut-in detection only applies to vehicles currently in the adjacent lateral monitoring band
        if not corridor_status.in_lateral_zone:
            return False, None

        x_m = corridor_status.lateral_offset_m
        # Right-side obstacle must move LEFT (v_lat <= -thresh); Left-side must move RIGHT (v_lat >= +thresh)
        approaching_center = (
            (x_m > 0.0 and v_lat_m_s <= -self.cutin_lat_speed)
            or (x_m < 0.0 and v_lat_m_s >= self.cutin_lat_speed)
        )

        if not approaching_center:
            return False, None

        # Time-To-Lane-Entry = remaining distance to primary boundary / lateral speed magnitude
        ttle = corridor_status.distance_to_primary_edge_m / max(abs(v_lat_m_s), 1e-4)
        ttle_rounded = round(float(ttle), 2)

        # Flag as active cut-in if it will enter the primary lane within the warning horizon
        is_cut_in = ttle_rounded <= self.ttc_warning_s
        return is_cut_in, ttle_rounded

    def assess_object(self, kinematics: TrackedKinematics) -> CollisionRiskAssessment:
        """
        Evaluates complete ISO 15623 collision risk for a single tracked 3D obstacle.

        Decision Logic:
          - PRIMARY_IMMEDIATE (|X| <= 1.6m, Z <= 5.0m):
              CRITICAL unless rapidly pulling away (v_rel < -0.5 m/s -> WARNING).
          - PRIMARY_HORIZON (|X| <= 1.6m, 5.0m < Z <= 35.0m):
              CRITICAL if TTC <= 1.5s; WARNING if TTC <= 2.5s; else SAFE.
          - LATERAL_ZONE (1.6m < |X| <= 3.5m):
              Evaluated ONLY for active cut-ins or tight immediate squeezes to prevent phantom braking.
          - OUT_OF_CORRIDOR:
              Always SAFE.

        Args:
            kinematics: TrackedKinematics instance from Phase 5 Tracker3D.

        Returns:
            CollisionRiskAssessment containing risk level, TTC, cut-in flags, and reason.
        """
        geom = kinematics.geometry_3d
        z_m = geom.longitudinal_z_m
        x_m = geom.lateral_x_m
        v_rel = kinematics.v_rel_m_s
        v_lat = kinematics.v_lat_m_s

        # 1. Spatial corridor evaluation (Phase 4 integration)
        c_status = self.corridor.evaluate_object(geom)

        # 2. ISO 15623 Time-To-Collision & lateral cut-in analysis
        ttc = self.compute_ttc(z_m, v_rel)
        is_cutting_in, ttle = self.detect_cut_in(c_status, v_lat)
        low_conf = geom.depth_confidence < self.min_depth_confidence

        risk_level = "SAFE"
        risk_reason = f"Clear / outside hazard thresholds (Zone: {c_status.zone})"

        # 3. Apply risk rules by physical corridor zone
        if c_status.zone == "PRIMARY_IMMEDIATE":
            # Any obstacle inside 5m bumper range is CRITICAL unless rapidly pulling away
            if v_rel >= -0.5:
                risk_level = "CRITICAL"
                risk_reason = (
                    f"Immediate bumper proximity in primary lane "
                    f"(Z={z_m:.1f}m <= {self.corridor.immediate_zone_m:.1f}m)"
                )
            else:
                risk_level = "WARNING"
                risk_reason = (
                    f"Tight bumper gap in primary lane (Z={z_m:.1f}m), "
                    f"target pulling away (v_rel={v_rel:.1f}m/s)"
                )

        elif c_status.zone == "PRIMARY_HORIZON":
            # Evaluate ISO 15623 TTC thresholds across the 5m-35m forward horizon
            if ttc <= self.ttc_critical_s:
                risk_level = "CRITICAL"
                risk_reason = (
                    f"Imminent collision in primary lane "
                    f"(TTC={ttc:.2f}s <= {self.ttc_critical_s:.1f}s)"
                )
            elif ttc <= self.ttc_warning_s:
                risk_level = "WARNING"
                risk_reason = (
                    f"Closing hazard in primary lane "
                    f"(TTC={ttc:.2f}s <= {self.ttc_warning_s:.1f}s)"
                )
            else:
                risk_level = "SAFE"
                ttc_str = f"{ttc:.2f}s" if np.isfinite(ttc) else "inf"
                risk_reason = (
                    f"Safe following horizon in primary lane "
                    f"(Z={z_m:.1f}m, TTC={ttc_str})"
                )

        elif c_status.zone == "LATERAL_ZONE":
            # Lateral zone only elevates risk for active cut-ins or very tight bumper squeezes
            if is_cutting_in:
                if ttc <= self.ttc_critical_s or c_status.in_immediate_zone:
                    risk_level = "CRITICAL"
                    risk_reason = (
                        f"Imminent lateral cut-in from {c_status.lateral_side} "
                        f"(TTLE={ttle}s, TTC={ttc:.2f}s)"
                    )
                else:
                    risk_level = "WARNING"
                    risk_reason = (
                        f"Active lateral cut-in from {c_status.lateral_side} "
                        f"(TTLE={ttle}s, v_lat={v_lat:.1f}m/s)"
                    )
            elif c_status.in_immediate_zone and c_status.distance_to_primary_edge_m < self.tight_squeeze_m:
                risk_level = "WARNING"
                risk_reason = (
                    f"Tight lateral clearance at bumper range "
                    f"({c_status.distance_to_primary_edge_m:.1f}m outside lane)"
                )
            else:
                risk_level = "SAFE"
                risk_reason = "Parallel traffic in adjacent lane (no cut-in trajectory)"

        return CollisionRiskAssessment(
            track_id=kinematics.track_id,
            class_id=kinematics.class_id,
            class_name=kinematics.class_name,
            distance_z_m=round(float(z_m), 2),
            lateral_x_m=round(float(x_m), 2),
            euclidean_distance_m=round(float(geom.euclidean_distance_m), 2),
            v_rel_m_s=round(float(v_rel), 2),
            v_lat_m_s=round(float(v_lat), 2),
            ttc_seconds=ttc,
            time_to_lane_entry_s=ttle,
            corridor_zone=c_status.zone,
            in_primary_corridor=c_status.in_primary_corridor,
            in_lateral_zone=c_status.in_lateral_zone,
            is_cutting_in=is_cutting_in,
            depth_confidence=geom.depth_confidence,
            low_confidence_flag=low_conf,
            risk_level=risk_level,
            risk_reason=risk_reason,
        )

    def assess_frame(
        self,
        kinematics_list: List[TrackedKinematics],
    ) -> List[CollisionRiskAssessment]:
        """
        Evaluates all tracked obstacles in a frame and sorts them from highest risk to lowest.

        Args:
            kinematics_list: List of TrackedKinematics instances from Tracker3D.update_frame().

        Returns:
            Priority-sorted list of CollisionRiskAssessment instances.
        """
        assessments = [self.assess_object(kin) for kin in kinematics_list]

        # Sort by: Risk priority (CRITICAL < WARNING < SAFE), then shortest TTC, then nearest Z
        assessments.sort(
            key=lambda a: (
                self.RISK_PRIORITY.get(a.risk_level, 99),
                a.ttc_seconds if np.isfinite(a.ttc_seconds) else 9999.0,
                a.distance_z_m,
            )
        )
        return assessments

    @staticmethod
    def summarize_frame_risk(
        assessments: List[CollisionRiskAssessment],
    ) -> Dict[str, Any]:
        """
        Aggregates per-object assessments into a single frame-level safety summary.
        Provides the `is_critical_frame` trigger used by Phase 6's event-driven Gemini API.

        Args:
            assessments: Priority-sorted list of CollisionRiskAssessment instances.

        Returns:
            Dictionary summarizing highest risk level, threat counts, min TTC, and critical trigger.
        """
        if not assessments:
            return {
                "highest_risk_level": "SAFE",
                "is_critical_frame": False,
                "critical_count": 0,
                "warning_count": 0,
                "min_ttc_s": None,
                "primary_threat_id": None,
            }

        crit_count = sum(1 for a in assessments if a.risk_level == "CRITICAL")
        warn_count = sum(1 for a in assessments if a.risk_level == "WARNING")
        finite_ttcs = [a.ttc_seconds for a in assessments if np.isfinite(a.ttc_seconds)]
        min_ttc = min(finite_ttcs) if finite_ttcs else None

        highest_level = assessments[0].risk_level  # Already sorted by RISK_PRIORITY
        primary_threat_id = assessments[0].track_id if highest_level != "SAFE" else None

        return {
            "highest_risk_level": highest_level,
            "is_critical_frame": crit_count > 0,
            "critical_count": crit_count,
            "warning_count": warn_count,
            "min_ttc_s": min_ttc,
            "primary_threat_id": primary_threat_id,
        }
