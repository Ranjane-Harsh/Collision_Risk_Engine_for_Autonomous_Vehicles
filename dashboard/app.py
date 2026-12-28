"""
DriveGuard 3D — Production 4D Interactive Inspection Dashboard (Phase 8).

Built purely over Phase 6 per-frame JSON metadata + multimodal artifacts and
Phase 7 evaluation reports (zero SQLite/Parquet dependencies):
  - 4-Way Synchronized Frame Viewer (Annotated, Raw, Mask PNG, Metric Depth)
  - Event-Driven Gemini VLM Cognitive Hazard Panel
  - Interactive 2D Bird's-Eye-View (BEV) Plotly Radar with Two-Zone Corridor
  - Continuous Risk / Minimum-TTC Timeline & Quick Critical Frame Jumpers
  - Pillars 1 & 3 Evaluation Benchmark Report Tab
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def load_all_metadata(output_root: str) -> List[Dict[str, Any]]:
    """
    Scans `<output_root>/metadata/*.json` and returns chronologically sorted
    per-frame metadata dictionaries.

    Args:
        output_root: Root directory created by Phase 6 DatasetExporter.

    Returns:
        List of parsed per-frame metadata dictionaries ordered by frame_idx.
    """
    meta_dir = Path(output_root) / "metadata"
    if not meta_dir.exists():
        return []

    records: List[Dict[str, Any]] = []
    for json_path in sorted(meta_dir.glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            records.append(json.load(f))
    records.sort(key=lambda r: r.get("frame_idx", 0))
    return records


def load_evaluation_report(output_root: str) -> Optional[Dict[str, Any]]:
    """
    Loads Phase 7 `evaluation_report.json` if present inside the output root.

    Args:
        output_root: Root directory containing exported dataset and optional report.

    Returns:
        Parsed evaluation report dict, or None if not yet generated.
    """
    report_path = Path(output_root) / "evaluation_report.json"
    if not report_path.exists():
        return None
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def colorize_depth_array(depth_m: np.ndarray) -> np.ndarray:
    """
    Converts a float32 metric depth array into a TURBO RGB colormap image for UI display.

    Args:
        depth_m: (H, W) float32 depth array in meters.

    Returns:
        (H, W, 3) uint8 RGB colorized image.
    """
    clipped = np.clip(depth_m, 0.5, 60.0)
    norm_u8 = cv2.normalize(clipped, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_bev_figure(
    frame_data: Dict[str, Any],
    primary_half_w: float = 1.6,
    lateral_half_w: float = 3.5,
    immediate_z: float = 5.0,
    horizon_z: float = 35.0,
) -> go.Figure:
    """
    Constructs an interactive Plotly 2D Bird's-Eye-View (BEV) radar plot showing the
    ego vehicle, Two-Zone 3D Corridor boundaries, and tracked obstacles in meters.

    Args:
        frame_data: Parsed per-frame JSON dictionary from Phase 6.
        primary_half_w: Half-width of primary lane (1.6m).
        lateral_half_w: Half-width of lateral cut-in zone (3.5m).
        immediate_z: Immediate bumper zone threshold (5.0m).
        horizon_z: Forward braking horizon (35.0m).

    Returns:
        Configured Plotly Figure ready for st.plotly_chart().
    """
    fig = go.Figure()

    # Draw Primary Driving Lane boundaries (+/- 1.6m)
    for x_line, name in ((-primary_half_w, "Primary Lane Left"), (primary_half_w, "Primary Lane Right")):
        fig.add_trace(go.Scatter(
            x=[x_line, x_line], y=[0, horizon_z],
            mode="lines",
            line=dict(color="#00E5FF", width=2),
            name=name,
        ))

    # Draw Lateral Cut-In Zone boundaries (+/- 3.5m)
    for x_line, name in ((-lateral_half_w, "Lateral Zone Left"), (lateral_half_w, "Lateral Zone Right")):
        fig.add_trace(go.Scatter(
            x=[x_line, x_line], y=[0, horizon_z],
            mode="lines",
            line=dict(color="#FFA726", width=1.5, dash="dash"),
            name=name,
        ))

    # Draw 5.0m Immediate Bumper Zone cross-bar
    fig.add_trace(go.Scatter(
        x=[-primary_half_w, primary_half_w], y=[immediate_z, immediate_z],
        mode="lines",
        line=dict(color="#FF5252", width=2, dash="dot"),
        name="Immediate Bumper Zone (5m)",
    ))

    # Plot Ego Vehicle triangle at origin (0, 0)
    fig.add_trace(go.Scatter(
        x=[0.0], y=[0.0],
        mode="markers+text",
        marker=dict(symbol="triangle-up", size=18, color="#00E676"),
        text=["EGO CAR"],
        textposition="bottom center",
        name="Ego Vehicle",
    ))

    risk_colors = {
        "CRITICAL": "#FF4B4B",
        "WARNING": "#FFA726",
        "SAFE": "#00E676",
    }

    objects = frame_data.get("objects", [])
    if objects:
        xs, zs, labels, colors, hovers = [], [], [], [], []
        for obj in objects:
            g = obj.get("geometry_3d", {})
            k = obj.get("kinematics", {})
            r = obj.get("iso_risk", {})

            x_m = float(g.get("lateral_x_m", 0.0))
            z_m = float(g.get("longitudinal_z_m", 0.0))
            lvl = r.get("risk_level", "SAFE")
            ttc = r.get("ttc_seconds")
            ttc_str = f"{ttc:.2f}s" if ttc is not None else "inf"

            xs.append(x_m)
            zs.append(z_m)
            labels.append(f"#{obj.get('track_id')} {obj.get('class_name')}")
            colors.append(risk_colors.get(lvl, "#00E676"))
            hovers.append(
                f"<b>Track #{obj.get('track_id')} ({obj.get('class_name')})</b><br>"
                f"Forward Z: {z_m:.2f} m | Lateral X: {x_m:+.2f} m<br>"
                f"Closing Speed: {k.get('v_rel_m_s', 0.0):.2f} m/s | Lat Speed: {k.get('v_lat_m_s', 0.0):+.2f} m/s<br>"
                f"TTC: {ttc_str} | Zone: {r.get('corridor_zone')}<br>"
                f"Depth Conf: {g.get('depth_confidence', 0.0):.2f}<br>"
                f"<b>Risk: {lvl}</b><br>{r.get('risk_reason', '')}"
            )

        fig.add_trace(go.Scatter(
            x=xs, y=zs,
            mode="markers+text",
            marker=dict(size=14, color=colors, line=dict(width=1.5, color="#FFFFFF")),
            text=labels,
            textposition="top center",
            hoverinfo="text",
            hovertext=hovers,
            name="Obstacles",
        ))

    fig.update_layout(
        xaxis=dict(title="Lateral Offset X (meters: -Left / +Right)", range=[-10, 10], zeroline=True),
        yaxis=dict(title="Forward Distance Z (meters)", range=[-2, horizon_z + 3], zeroline=True),
        template="plotly_dark",
        height=560,
        margin=dict(l=20, r=20, t=30, b=20),
        showlegend=True,
    )
    return fig


def build_risk_timeline_figure(records: List[Dict[str, Any]]) -> go.Figure:
    """
    Constructs a continuous timeline chart tracking minimum TTC and critical alert
    occurrences across the entire processed sequence.

    Args:
        records: All chronologically sorted per-frame metadata dictionaries.

    Returns:
        Plotly Figure visualizing minimum TTC over processed frame indices.
    """
    rows = []
    for rec in records:
        rs = rec.get("risk_summary", {})
        ttc_val = rs.get("min_ttc_s")
        # Clip missing/infinite TTC to 10.0s for clean timeline plotting
        ttc_plot = float(ttc_val) if ttc_val is not None else 10.0
        ttc_plot = min(ttc_plot, 10.0)
        rows.append({
            "frame_idx": rec.get("frame_idx", 0),
            "min_ttc_clipped_s": ttc_plot,
            "risk_level": rs.get("highest_risk_level", "SAFE"),
        })

    df = pd.DataFrame(rows)
    fig = px.line(
        df,
        x="frame_idx",
        y="min_ttc_clipped_s",
        markers=True,
        title="Minimum Time-To-Collision (TTC) Profile Across Frames (Lower = Higher Risk)",
        labels={"frame_idx": "Frame Index", "min_ttc_clipped_s": "Min TTC (seconds, capped at 10s)"},
        template="plotly_dark",
    )
    fig.add_hline(y=1.5, line_dash="dash", line_color="#FF4B4B", annotation_text="CRITICAL (1.5s)")
    fig.add_hline(y=2.5, line_dash="dash", line_color="#FFA726", annotation_text="WARNING (2.5s)")
    fig.update_yaxes(range=[0, 10.5])
    return fig


def render_dashboard() -> None:
    """Main Streamlit UI rendering loop for DriveGuard 3D."""
    st.set_page_config(
        page_title="DriveGuard 3D — Collision Risk Explorer",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("🚗 DriveGuard 3D")
    st.sidebar.caption("Vision-Centric 3D Collision Risk Engine")

    output_root = st.sidebar.text_input("Dataset Output Root", value="dataset_output")
    records = load_all_metadata(output_root)

    if not records:
        st.warning(f"No exported metadata found in `{output_root}/metadata/`. Run `python main.py` first.")
        st.stop()

    # Maintain selected frame index cleanly in session state so quick-jump buttons work
    if "selected_frame_pos" not in st.session_state:
        st.session_state.selected_frame_pos = 0

    # Clamp in case directory changed to a shorter sequence
    max_pos = len(records) - 1
    st.session_state.selected_frame_pos = min(st.session_state.selected_frame_pos, max_pos)

    # Quick Critical Event Jump Buttons in Sidebar
    critical_items = [
        (idx, rec) for idx, rec in enumerate(records)
        if rec.get("risk_summary", {}).get("is_critical_frame", False)
    ]
    if critical_items:
        st.sidebar.markdown("---")
        st.sidebar.subheader(f"🚨 Critical Hazards ({len(critical_items)})")
        for pos, crit_rec in critical_items[:8]:
            fid = crit_rec.get("frame_idx", pos)
            ttc = crit_rec.get("risk_summary", {}).get("min_ttc_s")
            ttc_label = f"{ttc:.2f}s" if ttc is not None else "Bumper"
            if st.sidebar.button(f"Jump → Frame {fid:04d} (TTC: {ttc_label})", key=f"jump_{pos}"):
                st.session_state.selected_frame_pos = pos

    st.sidebar.markdown("---")
    selected_pos = st.sidebar.slider(
        "Frame Scrubber",
        min_value=0,
        max_value=max_pos,
        value=st.session_state.selected_frame_pos,
    )
    st.session_state.selected_frame_pos = selected_pos

    frame_data = records[selected_pos]
    rs = frame_data.get("risk_summary", {})
    cog = frame_data.get("cognitive_assessment", {})
    files = frame_data.get("files", {})
    root_path = Path(output_root)

    # Top KPI Metrics Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Frame Index", f"#{frame_data.get('frame_idx', 0)}")
    k2.metric("Safety Status", rs.get("highest_risk_level", "SAFE"))
    min_ttc = rs.get("min_ttc_s")
    k3.metric("Min TTC", f"{min_ttc:.2f} s" if min_ttc is not None else "∞ (Safe)")
    k4.metric("Tracked Obstacles", f"{frame_data.get('num_detected_objects', 0)}")
    k5.metric("VLM Reasoner", f"{cog.get('source', 'dormant').upper()}")

    st.markdown("---")

    tab_vis, tab_bev, tab_table, tab_eval = st.tabs([
        "📸 4-Modality Frame Viewer",
        "📡 Interactive 2D BEV Radar",
        "📊 Kinematics & TTC Timeline",
        "📈 Evaluation Report (Pillars 1 & 3)",
    ])

    with tab_vis:
        c_top1, c_top2 = st.columns(2)
        with c_top1:
            st.subheader("1. Risk-Annotated 3D Corridor View")
            ann_rel = files.get("annotated_image")
            if ann_rel and (root_path / ann_rel).exists():
                img_bgr = cv2.imread(str(root_path / ann_rel))
                if img_bgr is not None:
                    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("Annotated frame image not available.")

        with c_top2:
            st.subheader("2. Metric Depth Map (TURBO)")
            depth_rel = files.get("depth_npy")
            if depth_rel and (root_path / depth_rel).exists():
                depth_arr = np.load(str(root_path / depth_rel))
                st.image(colorize_depth_array(depth_arr), use_container_width=True)
            else:
                st.info("Metric depth .npy file not available.")

        c_bot1, c_bot2 = st.columns(2)
        with c_bot1:
            st.subheader("3. Composite Instance Mask PNG")
            mask_rel = files.get("mask_png")
            if mask_rel and (root_path / mask_rel).exists():
                mask_bgr = cv2.imread(str(root_path / mask_rel))
                if mask_bgr is not None:
                    st.image(cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("Composite mask PNG not available.")

        with c_bot2:
            st.subheader("4. Raw Camera Frame")
            raw_rel = files.get("raw_image")
            if raw_rel and (root_path / raw_rel).exists():
                raw_bgr = cv2.imread(str(root_path / raw_rel))
                if raw_bgr is not None:
                    st.image(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("Raw image not available.")

        st.markdown("### 🧠 Event-Driven VLM Cognitive Reasoning (Gemini 2.0 Flash)")
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            st.write(f"**Scene Summary:** {cog.get('scene_summary', 'N/A')}")
            st.write(f"**VRU Hazard Check:** {cog.get('vru_hazard_check', 'N/A')}")
            st.write(f"**Visual Cues Observed:** {cog.get('visual_cues_observed', 'N/A')}")
            st.write(f"**Counterfactual Risk:** {cog.get('counterfactual_risk', 'N/A')}")
        with col_c2:
            action_text = cog.get("recommended_action", "N/A")
            if cog.get("triggered", False):
                st.error(f"**CRITICAL CONTROL ACTION:**\n\n{action_text}")
            else:
                st.success(f"**Nominal Advisory:**\n\n{action_text}")

    with tab_bev:
        st.subheader("Interactive 2D Bird's-Eye-View (BEV) Spatial Radar")
        st.plotly_chart(build_bev_figure(frame_data), use_container_width=True)

    with tab_table:
        st.subheader("Sequence TTC Risk Profile")
        st.plotly_chart(build_risk_timeline_figure(records), use_container_width=True)

        st.subheader("Active Obstacles in Selected Frame")
        objs = frame_data.get("objects", [])
        if objs:
            table_rows = []
            for o in objs:
                g = o.get("geometry_3d", {})
                k = o.get("kinematics", {})
                r = o.get("iso_risk", {})
                table_rows.append({
                    "Track ID": o.get("track_id"),
                    "Class": o.get("class_name"),
                    "Forward Z (m)": g.get("longitudinal_z_m"),
                    "Lateral X (m)": g.get("lateral_x_m"),
                    "Closing v_rel (m/s)": k.get("v_rel_m_s"),
                    "Lateral v_lat (m/s)": k.get("v_lat_m_s"),
                    "TTC (s)": r.get("ttc_seconds"),
                    "Zone": r.get("corridor_zone"),
                    "Cut-In": r.get("is_cutting_in"),
                    "Depth Conf": g.get("depth_confidence"),
                    "Risk Level": r.get("risk_level"),
                    "Reason": r.get("risk_reason"),
                })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
        else:
            st.info("No obstacles detected in this frame.")

    with tab_eval:
        st.subheader("nuScenes Ground-Truth Benchmark (Pillars 1 & 3)")
        eval_data = load_evaluation_report(output_root)
        if eval_data is None:
            st.info(
                "No `evaluation_report.json` found yet. Run `python main.py --source nuscenes --evaluate` "
                "or `python main.py --eval-only` to generate LiDAR benchmark metrics."
            )
        else:
            p1 = eval_data.get("pillar_1_3d_localization", {})
            p3 = eval_data.get("pillar_3_collision_reliability", {})

            st.markdown("#### Pillar 1: 3D Localization & Metric Depth Accuracy")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("mATE (3D Error)", f"{p1.get('mate_m')} m" if p1.get("mate_m") is not None else "N/A")
            m2.metric("Longitudinal MAE |Z|", f"{p1.get('mae_longitudinal_z_m')} m" if p1.get("mae_longitudinal_z_m") is not None else "N/A")
            m3.metric("Dense Depth AbsRel", f"{p1.get('dense_depth_abs_rel')}" if p1.get("dense_depth_abs_rel") is not None else "N/A")
            m4.metric("3D Detection Recall", f"{p1.get('detection_recall_pct', 0.0)}%")

            st.markdown("#### Pillar 3: Collision Warning Reliability (ISO 15623)")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Critical Warning Recall", f"{p3.get('critical_recall_pct')}%" if p3.get("critical_recall_pct") is not None else "N/A")
            r2.metric("False Alarm Rate (FAR)", f"{p3.get('false_alarm_rate_pct')}%" if p3.get("false_alarm_rate_pct") is not None else "N/A")
            r3.metric("Hazard F1-Score", f"{p3.get('f1_score_pct')}%" if p3.get("f1_score_pct") is not None else "N/A")
            r4.metric("Mean Alert Lead Time", f"{p3.get('mean_lead_time_s')} s" if p3.get("mean_lead_time_s") is not None else "N/A")


if __name__ == "__main__":
    render_dashboard()
