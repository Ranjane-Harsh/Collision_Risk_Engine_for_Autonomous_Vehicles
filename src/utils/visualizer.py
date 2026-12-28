"""
Visualization & Rendering Utilities for DriveGuard 3D.
Renders 3D projected safety corridors, ISO risk bounding overlays, HUD banners,
and embedded 2D Bird's-Eye-View (BEV) radar plots.
"""
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from src.geometry.corridor import TwoZoneMetricCorridor
from src.perception.detector import DetectionResult
from src.risk.collision_engine import CollisionRiskAssessment


class SceneVisualizer:
    """
    Combines Phase 2 instance masks, Phase 4 3D projected safety corridors,
    and Phase 5 ISO 15623 TTC alerts into rich visual frames + BEV radar insets.
    """

    # BGR color palette indexed by ISO risk severity
    RISK_COLORS_BGR: Dict[str, tuple] = {
        "CRITICAL": (0, 0, 255),     # Bright Red
        "WARNING": (0, 165, 255),    # Amber / Orange
        "SAFE": (50, 205, 50),       # Lime Green
    }

    def __init__(
        self,
        corridor: TwoZoneMetricCorridor,
        camera_height_m: float = 1.55,
    ):
        """
        Initializes the SceneVisualizer with calibrated corridor geometry.

        Args:
            corridor: TwoZoneMetricCorridor instance used to project 3D lane lines.
            camera_height_m: Camera mounting height above asphalt (1.55m for nuScenes).
        """
        self.corridor = corridor
        self.camera_height_m = float(camera_height_m)

    def draw_corridor_overlay(
        self,
        frame_bgr: np.ndarray,
        K: np.ndarray,
    ) -> np.ndarray:
        """
        Projects 3D metric corridor boundary lines onto the 2D camera image
        and draws a semi-transparent primary lane ribbon plus immediate bumper line.

        Args:
            frame_bgr: Input BGR frame (H, W, 3).
            K: (3, 3) scaled camera intrinsic matrix for the current frame.

        Returns:
            Frame with projected 3D metric corridor overlaid.
        """
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        lines = self.corridor.project_corridor_to_image(
            K=K,
            camera_height_m=self.camera_height_m,
            start_z_m=3.0,
            num_steps=20,
        )

        # Clip projected points slightly to prevent OpenCV overflow on extreme coordinates
        def _clip_pts(pts: np.ndarray) -> np.ndarray:
            clipped = pts.copy()
            clipped[:, 0] = np.clip(clipped[:, 0], -w, 2 * w)
            clipped[:, 1] = np.clip(clipped[:, 1], -h, 2 * h)
            return clipped

        p_left = _clip_pts(lines["primary_left"])
        p_right = _clip_pts(lines["primary_right"])
        l_left = _clip_pts(lines["lateral_left"])
        l_right = _clip_pts(lines["lateral_right"])
        imm_bar = _clip_pts(lines["immediate_bar"])

        # Fill semi-transparent polygon inside the primary driving corridor [-1.6m, +1.6m]
        poly_pts = np.vstack((p_left, p_right[::-1]))
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly_pts], (180, 140, 20))
        canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)

        # Draw solid cyan primary corridor rails and dashed/thin amber lateral cut-in bounds
        cv2.polylines(canvas, [p_left], isClosed=False, color=(255, 220, 0), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [p_right], isClosed=False, color=(255, 220, 0), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [l_left], isClosed=False, color=(0, 180, 255), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [l_right], isClosed=False, color=(0, 180, 255), thickness=1, lineType=cv2.LINE_AA)

        # Draw horizontal red-orange line marking the 5.0m Immediate Bumper Zone boundary
        cv2.line(canvas, tuple(imm_bar[0]), tuple(imm_bar[1]), (0, 80, 255), 2, cv2.LINE_AA)
        return canvas

    def render_bev_radar(
        self,
        assessments: List[CollisionRiskAssessment],
        size_px: int = 190,
        lateral_range_m: float = 10.0,
    ) -> np.ndarray:
        """
        Renders a compact 2D Bird's-Eye-View (BEV) radar inset showing the ego vehicle,
        Primary & Lateral corridors, and all tracked obstacles at metric (X, Z) coordinates.

        Args:
            assessments: List of Phase 5 CollisionRiskAssessment results.
            size_px: Square pixel dimension of the BEV radar inset.
            lateral_range_m: Half-width of the radar field of view in meters (+/-10m).

        Returns:
            (size_px, size_px, 3) BGR radar image.
        """
        radar = np.full((size_px, size_px, 3), (22, 24, 28), dtype=np.uint8)
        cx = size_px // 2
        ego_y = size_px - 16
        max_z = float(self.corridor.horizon_zone_m)

        # Pixels-per-meter scaling along lateral X and forward Z axes
        scale_x = (size_px / 2.0) / lateral_range_m
        scale_z = (size_px - 28) / max_z

        # Draw range rings at 10m, 20m, 30m
        for r_m in (10.0, 20.0, 30.0):
            if r_m <= max_z:
                ry = int(ego_y - r_m * scale_z)
                cv2.line(radar, (8, ry), (size_px - 8, ry), (50, 55, 62), 1)
                cv2.putText(radar, f"{int(r_m)}m", (6, ry - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 125, 130), 1)

        # Draw Lateral Zone bounds (+/-3.5m) and Primary Corridor bounds (+/-1.6m)
        top_y = int(ego_y - max_z * scale_z)
        for half_w, color in (
            (self.corridor.lateral_half_width_m, (0, 110, 150)),
            (self.corridor.primary_half_width_m, (200, 170, 0)),
        ):
            lx = int(cx - half_w * scale_x)
            rx = int(cx + half_w * scale_x)
            cv2.line(radar, (lx, ego_y), (lx, top_y), color, 1)
            cv2.line(radar, (rx, ego_y), (rx, top_y), color, 1)

        # Draw ego vehicle rectangle at bottom center (0, 0)
        cv2.rectangle(radar, (cx - 6, ego_y - 10), (cx + 6, ego_y + 2), (255, 200, 0), -1)

        # Plot each detected obstacle as a risk-colored dot + closing velocity vector
        for a in assessments:
            if 0.3 <= a.distance_z_m <= max_z and abs(a.lateral_x_m) <= lateral_range_m:
                px = int(cx + a.lateral_x_m * scale_x)
                py = int(ego_y - a.distance_z_m * scale_z)
                color = self.RISK_COLORS_BGR.get(a.risk_level, (50, 205, 50))

                radius = 5 if a.risk_level == "CRITICAL" else 4
                cv2.circle(radar, (px, py), radius, color, -1)

                # Draw short arrow showing closing direction toward ego vehicle
                if a.v_rel_m_s > 0.5:
                    arrow_dy = int(min(a.v_rel_m_s * 1.5, 18))
                    cv2.arrowedLine(radar, (px, py), (px, min(ego_y, py + arrow_dy)), color, 1, tipLength=0.35)

                cv2.putText(radar, f"#{a.track_id}", (px + 5, py + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (235, 235, 235), 1)

        cv2.putText(radar, "BEV RADAR (m)", (8, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 205, 210), 1)
        return radar

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        K: np.ndarray,
        detections: List[DetectionResult],
        assessments: List[CollisionRiskAssessment],
        risk_summary: Dict[str, Any],
        vlm_triggered: bool = False,
        draw_bev_inset: bool = True,
    ) -> np.ndarray:
        """
        Renders the complete annotated frame combining projected 3D corridor,
        risk-colored mask contours, 3D TTC badges, top HUD bar, and BEV radar inset.

        Args:
            frame_bgr: Input BGR camera frame.
            K: (3, 3) scaled camera intrinsic matrix.
            detections: Phase 2 DetectionResult list.
            assessments: Phase 5 CollisionRiskAssessment list.
            risk_summary: Aggregated frame risk summary dictionary.
            vlm_triggered: True if Gemini VLM cognitive reasoning ran on this frame.
            draw_bev_inset: Whether to composite the 2D BEV radar in the top-right corner.

        Returns:
            Fully annotated BGR image ready for export and dashboard review.
        """
        # 1. Overlay projected 3D corridor ground bounds
        annotated = self.draw_corridor_overlay(frame_bgr, K)
        h, w = annotated.shape[:2]

        # Lookup map to align 2D detections with 3D ISO risk results
        risk_by_id: Dict[int, CollisionRiskAssessment] = {
            a.track_id: a for a in assessments if a.track_id >= 0
        }

        # 2. Draw risk-colored masks, bounding boxes, and 3D TTC labels per object
        for det in detections:
            risk = risk_by_id.get(det.track_id)
            level = risk.risk_level if risk is not None else "SAFE"
            color = self.RISK_COLORS_BGR.get(level, (50, 205, 50))

            # Draw crisp segmentation contour around the object silhouette
            if det.mask_binary is not None and np.any(det.mask_binary):
                contours, _ = cv2.findContours(
                    det.mask_binary.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(annotated, contours, -1, color, 2)

            x1, y1, x2, y2 = det.bbox_xyxy
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            if risk is not None:
                ttc_str = f"TTC:{risk.ttc_seconds:.1f}s" if np.isfinite(risk.ttc_seconds) else "TTC:inf"
                badge = f"#{det.track_id} {det.class_name} | {risk.distance_z_m:.1f}m | {ttc_str} | {level}"
            else:
                badge = f"#{det.track_id} {det.class_name}"

            (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - 19)), (x1 + tw + 6, max(19, y1)), color, -1)
            cv2.putText(
                annotated,
                badge,
                (x1 + 3, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 3. Draw top telemetry HUD bar
        hud_h = 32
        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, hud_h), (18, 20, 24), -1)
        annotated = cv2.addWeighted(hud_overlay, 0.78, annotated, 0.22, 0)

        highest = risk_summary.get("highest_risk_level", "SAFE")
        hud_color = self.RISK_COLORS_BGR.get(highest, (50, 205, 50))
        min_ttc = risk_summary.get("min_ttc_s")
        ttc_disp = f"{min_ttc:.2f}s" if (min_ttc is not None and np.isfinite(min_ttc)) else "N/A"
        vlm_tag = " | VLM: ACTIVE" if vlm_triggered else ""

        hud_text = (
            f"DRIVEGUARD 3D | STATUS: {highest} | OBJECTS: {len(detections)} "
            f"| MIN TTC: {ttc_disp}{vlm_tag}"
        )
        cv2.putText(annotated, hud_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.47, hud_color, 1, cv2.LINE_AA)

        # 4. Composite 2D BEV Radar inset into top-right corner below HUD
        if draw_bev_inset and w >= 300 and h >= 260:
            radar = self.render_bev_radar(assessments, size_px=190)
            rh, rw = radar.shape[:2]
            y_off = hud_h + 8
            x_off = w - rw - 8
            annotated[y_off:y_off + rh, x_off:x_off + rw] = radar
            cv2.rectangle(annotated, (x_off, y_off), (x_off + rw, y_off + rh), (180, 185, 190), 1)

        return annotated
