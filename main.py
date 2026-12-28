"""
DriveGuard 3D — Main End-to-End Execution Pipeline (Phase 8).

Connects Phases 1 through 7 into a single memory-bounded CLI orchestrator:
  - Supports Two-Pass Sequential GPU execution (Pass 1: YOLO11x-seg -> Pass 2: Metric Depth + 3D Risk)
    so Large/X-Large foundation models never collide inside 4GB GTX 1650 VRAM.
  - Supports Single-Pass execution for larger GPUs or lightweight runs.
  - Supports nuScenes scenes, raw image directories (KITTI/custom), and MP4/AVI videos.
  - Optionally runs Phase 7 ground-truth evaluation (Pillars 1 & 3) automatically.
"""
import argparse
import gc
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.cognitive.vlm_reasoner import EventDrivenVLMReasoner
from src.dataset.nuscenes_loader import FramePacket, NuScenesLoader
from src.depth.metric_depth_estimator import MetricDepthEstimator
from src.dynamics.tracker_3d import Tracker3D
from src.evaluation.evaluate import DriveGuardEvaluator
from src.geometry.corridor import TwoZoneMetricCorridor
from src.geometry.unprojector import PointCloudUnprojector
from src.perception.detector import DetectionResult, PerceptionEngine
from src.risk.collision_engine import CollisionRiskEngine
from src.storage.exporter import DatasetExporter
from src.utils.visualizer import SceneVisualizer


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Loads YAML pipeline configuration from disk.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stream_video_file(
    video_path: str,
    loader: NuScenesLoader,
    max_frames: Optional[int] = None,
    frame_skip: int = 1,
) -> Iterator[FramePacket]:
    """
    Streams frames from an MP4/AVI/MOV video file and wraps them into calibrated
    FramePacket containers using scaled fallback camera intrinsics.

    Args:
        video_path: Path to the video file.
        loader: Configured NuScenesLoader used for resizing and scaling K.
        max_frames: Optional maximum number of processed frames to yield.
        frame_skip: Temporal stride (e.g., 3 samples every 3rd frame from 30 FPS -> 10 FPS).

    Yields:
        FramePacket instances ready for perception and depth inference.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Unable to open video stream: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    K_orig = np.array([
        [loader.default_intrinsics["fx"], 0.0, loader.default_intrinsics["cx"]],
        [0.0, loader.default_intrinsics["fy"], loader.default_intrinsics["cy"]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    raw_idx = 0
    proc_idx = 0
    try:
        while cap.isOpened():
            if max_frames and proc_idx >= max_frames:
                break
            ret, img_raw = cap.read()
            if not ret or img_raw is None:
                break
            if raw_idx % max(1, frame_skip) != 0:
                raw_idx += 1
                continue

            orig_h, orig_w = img_raw.shape[:2]
            img_resized = cv2.resize(
                img_raw, (loader.target_w, loader.target_h), interpolation=cv2.INTER_LINEAR
            )
            K_scaled, inv_K = loader.scale_intrinsics(K_orig, orig_w, orig_h)

            yield FramePacket(
                frame_idx=proc_idx,
                timestamp_ms=float((raw_idx / fps) * 1000.0),
                image_bgr=img_resized,
                image_raw_shape=(orig_h, orig_w),
                K=K_scaled,
                inv_K=inv_K,
                ego_pose=None,
                sample_token=f"video_frame_{proc_idx}",
            )
            raw_idx += 1
            proc_idx += 1
    finally:
        cap.release()


def build_frame_packets(
    config: Dict[str, Any],
    source: str = "nuscenes",
    scene_idx: int = 0,
    max_frames: Optional[int] = None,
    frame_skip: int = 1,
) -> List[FramePacket]:
    """
    Collects calibrated FramePackets from nuScenes, a raw image folder, or a video file.

    Args:
        config: Parsed configuration dictionary.
        source: 'nuscenes', a directory path of images, or a video file path.
        scene_idx: Scene index when streaming from nuScenes devkit.
        max_frames: Maximum number of frames to load.
        frame_skip: Frame stride for video files.

    Returns:
        Ordered list of FramePacket instances.
    """
    d_cfg = config.get("dataset", {})
    cam_fb = config.get("camera_fallback", {})
    loader = NuScenesLoader(
        data_root=str(d_cfg.get("data_root", "data/nuscenes")),
        version=str(d_cfg.get("version", "v1.0-mini")),
        channel=str(d_cfg.get("camera_channel", "CAM_FRONT")),
        resize_dim=(int(d_cfg.get("resize_width", 800)), int(d_cfg.get("resize_height", 450))),
        fallback_intrinsics=cam_fb,
    )

    if source.lower() == "nuscenes":
        return list(loader.stream_scene(scene_idx=scene_idx, max_frames=max_frames))

    src_path = Path(source)
    if src_path.is_dir():
        return list(loader.stream_folder(str(src_path), max_frames=max_frames))
    if src_path.is_file():
        return list(stream_video_file(str(src_path), loader, max_frames=max_frames, frame_skip=frame_skip))

    raise FileNotFoundError(f"Input source not found: '{source}'")


def _release_gpu_memory(model_obj: Any) -> None:
    """
    Explicitly deletes a loaded GPU model and runs garbage collection + CUDA cache flush.
    Critical between Pass 1 (YOLO11x-seg) and Pass 2 (Metric3D) on 4GB VRAM GPUs.

    Args:
        model_obj: Model wrapper instance to unload from memory.
    """
    del model_obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _process_depth_through_export(
    packet: FramePacket,
    detections: List[DetectionResult],
    depth_estimator: MetricDepthEstimator,
    unprojector: PointCloudUnprojector,
    tracker: Tracker3D,
    risk_engine: CollisionRiskEngine,
    vlm_reasoner: EventDrivenVLMReasoner,
    visualizer: SceneVisualizer,
    exporter: DatasetExporter,
) -> Dict[str, Any]:
    """
    Executes Phases 3 through 6 on a single frame given its FramePacket and Phase 2 detections:
      Depth Inference -> 3D Back-Projection -> 3D Tracking -> ISO 15623 Risk
      -> Event-Driven VLM -> Visual Overlay -> Multi-Modal Disk Export.

    Args:
        packet: Calibrated FramePacket from Phase 1.
        detections: List of DetectionResult instances from Phase 2.
        depth_estimator: Initialized MetricDepthEstimator (Phase 3).
        unprojector: Initialized PointCloudUnprojector (Phase 4).
        tracker: Initialized Tracker3D (Phase 5).
        risk_engine: Initialized CollisionRiskEngine (Phase 5).
        vlm_reasoner: Initialized EventDrivenVLMReasoner (Phase 6).
        visualizer: Initialized SceneVisualizer (Phase 8).
        exporter: Initialized DatasetExporter (Phase 6).

    Returns:
        Frame-level risk summary dictionary for logging and telemetry aggregation.
    """
    # Convert BGR frame to RGB for Depth model forward pass
    frame_rgb = cv2.cvtColor(packet.image_bgr, cv2.COLOR_BGR2RGB)
    focal_px = float(packet.K[0, 0])

    # Phase 3: Zero-shot metric depth + epistemic confidence map
    depth_out = depth_estimator.infer_depth(frame_rgb, focal_length_px=focal_px)

    # Phase 4: Back-project segmented masks into 3D camera coordinates (X, Y, Z)
    objects_3d = unprojector.unproject_frame(
        detections=detections,
        depth_meters=depth_out.depth_meters,
        K=packet.K,
        inv_K=packet.inv_K,
        confidence_map=depth_out.confidence_map,
    )

    # Phase 5: Update rolling 3D trajectories & compute ISO 15623 TTC risks
    kinematics = tracker.update_frame(objects_3d, timestamp_ms=packet.timestamp_ms)
    assessments = risk_engine.assess_frame(kinematics)
    risk_summary = risk_engine.summarize_frame_risk(assessments)

    # Phase 6: Event-driven multimodal Gemini 2.0 VLM reasoning (CRITICAL frames only)
    cognitive_out = vlm_reasoner.analyze_frame(
        frame_idx=packet.frame_idx,
        timestamp_ms=packet.timestamp_ms,
        frame_bgr=packet.image_bgr,
        assessments=assessments,
        risk_summary=risk_summary,
    )

    # Phase 8 Visual Overlay + Phase 6 Multi-Modal Disk Export
    annotated_bgr = visualizer.render_frame(
        frame_bgr=packet.image_bgr,
        K=packet.K,
        detections=detections,
        assessments=assessments,
        risk_summary=risk_summary,
        vlm_triggered=cognitive_out.triggered,
        draw_bev_inset=True,
    )

    exporter.export_frame(
        frame_idx=packet.frame_idx,
        timestamp_ms=packet.timestamp_ms,
        raw_bgr=packet.image_bgr,
        K=packet.K,
        detections=detections,
        kinematics=kinematics,
        assessments=assessments,
        risk_summary=risk_summary,
        cognitive_assessment=cognitive_out,
        depth_meters=depth_out.depth_meters,
        annotated_bgr=annotated_bgr,
        sample_token=packet.sample_token,
    )
    return risk_summary


def run_pipeline(
    config_path: str = "config/config.yaml",
    source: str = "nuscenes",
    scene_idx: int = 0,
    max_frames: Optional[int] = None,
    frame_skip: int = 1,
    output_dir: Optional[str] = None,
    yolo_model: Optional[str] = None,
    two_pass: Optional[bool] = None,
    device: Optional[str] = None,
    run_eval: bool = False,
) -> Dict[str, Any]:
    """
    Orchestrates the complete DriveGuard 3D pipeline from ingestion through export
    and optional ground-truth evaluation.

    Args:
        config_path: Path to YAML config file.
        source: 'nuscenes', image directory path, or video file path.
        scene_idx: nuScenes scene index (ignored for folder/video inputs).
        max_frames: Optional frame limit for quick runs or benchmarking.
        frame_skip: Stride when reading video files.
        output_dir: Override storage.output_root from config.
        yolo_model: Override perception.model_name (e.g., 'yolo11x-seg.pt').
        two_pass: True for sequential VRAM-safe passes, False for single-pass co-residence.
        device: Override system.device ('cuda' or 'cpu').
        run_eval: If True and source == 'nuscenes', executes Phase 7 evaluation after export.

    Returns:
        Summary dictionary containing processed frame count, throughput FPS, critical frames, and export stats.
    """
    config = load_config(config_path)
    sys_cfg = config.get("system", {})
    perc_cfg = config.get("perception", {})
    depth_cfg = config.get("depth", {})
    cam_fb = config.get("camera_fallback", {})

    target_device = device or str(sys_cfg.get("device", "cuda"))
    if target_device == "cuda" and not torch.cuda.is_available():
        target_device = "cpu"
    half_precision = bool(sys_cfg.get("half_precision", True)) and (target_device == "cuda")
    use_two_pass = bool(sys_cfg.get("two_pass_vram_safe", True)) if two_pass is None else bool(two_pass)

    if output_dir is not None:
        config.setdefault("storage", {})["output_root"] = output_dir

    model_weights = yolo_model or str(perc_cfg.get("model_name", "yolo11x-seg.pt"))

    print("=" * 65)
    print(f"DRIVEGUARD 3D PIPELINE | Device: {target_device.upper()} (FP16: {half_precision})")
    print(f"Execution Mode: {'TWO-PASS SEQUENTIAL (4GB VRAM Safe)' if use_two_pass else 'SINGLE-PASS'}")
    print(f"Source: {source} | Perception: {model_weights}")
    print("=" * 65)

    t_start = time.time()
    packets = build_frame_packets(
        config=config,
        source=source,
        scene_idx=scene_idx,
        max_frames=max_frames,
        frame_skip=frame_skip,
    )
    if not packets:
        raise RuntimeError("No frames loaded from input source.")

    # Initialize stateless CPU geometry, tracking, risk, cognitive, and export modules
    unprojector = PointCloudUnprojector(
        min_confidence=float(depth_cfg.get("min_confidence", 0.40))
    )
    corridor = TwoZoneMetricCorridor.from_config(config)
    tracker = Tracker3D(history_k=5, max_disappeared=15)
    risk_engine = CollisionRiskEngine.from_config(config)
    vlm_reasoner = EventDrivenVLMReasoner.from_config(config)
    visualizer = SceneVisualizer(
        corridor=corridor,
        camera_height_m=float(cam_fb.get("mounting_height_m", 1.55)),
    )
    exporter = DatasetExporter.from_config(config)

    critical_frames_count = 0

    if use_two_pass:
        # ── PASS 1: Perception Only (YOLO11x-seg + ByteTrack) ──
        detector = PerceptionEngine(
            model_name=model_weights,
            confidence_threshold=float(perc_cfg.get("confidence_threshold", 0.35)),
            iou_threshold=float(perc_cfg.get("iou_threshold", 0.45)),
            device=target_device,
            half_precision=half_precision,
            tracked_classes=perc_cfg.get("tracked_classes"),
        )
        all_detections: List[List[DetectionResult]] = []
        for pkt in tqdm(packets, desc="Pass 1/2 [Perception + ByteTrack]"):
            all_detections.append(detector.detect_and_track(pkt.image_bgr))

        # Unload YOLO from GPU before loading Metric Depth model
        _release_gpu_memory(detector)

        # ── PASS 2: Metric Depth -> 3D Unprojection -> Risk -> VLM -> Export ──
        depth_estimator = MetricDepthEstimator(
            device=target_device,
            half_precision=half_precision,
            min_depth_m=float(depth_cfg.get("min_depth_m", 0.5)),
            max_depth_m=float(depth_cfg.get("max_depth_m", 80.0)),
        )
        for pkt, dets in tqdm(zip(packets, all_detections), total=len(packets), desc="Pass 2/2 [Depth + 3D Risk]"):
            summary = _process_depth_through_export(
                pkt, dets, depth_estimator, unprojector, tracker,
                risk_engine, vlm_reasoner, visualizer, exporter
            )
            if summary.get("is_critical_frame"):
                critical_frames_count += 1

        _release_gpu_memory(depth_estimator)

    else:
        # ── SINGLE-PASS CO-RESIDENT EXECUTION ──
        detector = PerceptionEngine(
            model_name=model_weights,
            confidence_threshold=float(perc_cfg.get("confidence_threshold", 0.35)),
            iou_threshold=float(perc_cfg.get("iou_threshold", 0.45)),
            device=target_device,
            half_precision=half_precision,
            tracked_classes=perc_cfg.get("tracked_classes"),
        )
        depth_estimator = MetricDepthEstimator(
            device=target_device,
            half_precision=half_precision,
            min_depth_m=float(depth_cfg.get("min_depth_m", 0.5)),
            max_depth_m=float(depth_cfg.get("max_depth_m", 80.0)),
        )
        for pkt in tqdm(packets, desc="Single-Pass [4D Pipeline]"):
            dets = detector.detect_and_track(pkt.image_bgr)
            summary = _process_depth_through_export(
                pkt, dets, depth_estimator, unprojector, tracker,
                risk_engine, vlm_reasoner, visualizer, exporter
            )
            if summary.get("is_critical_frame"):
                critical_frames_count += 1

        _release_gpu_memory(detector)
        _release_gpu_memory(depth_estimator)

    elapsed_s = max(time.time() - t_start, 1e-4)
    fps_eff = len(packets) / elapsed_s
    stats = exporter.get_export_stats()

    print("\n" + "-" * 65)
    print(f"✅ Completed {len(packets)} frames in {elapsed_s:.2f}s ({fps_eff:.2f} FPS)")
    print(f"🚨 Critical Collision Frames Flagged: {critical_frames_count}")
    print(f"📦 Exported Modalities ({exporter.root}): {stats}")
    print("-" * 65)

    # Optional Phase 7 ground-truth benchmarking against nuScenes LiDAR
    eval_report = None
    if run_eval and source.lower() == "nuscenes":
        d_cfg = config.get("dataset", {})
        evaluator = DriveGuardEvaluator.from_config(config)
        eval_report = evaluator.evaluate_from_directory(
            output_root=str(exporter.root),
            nusc_dataroot=str(d_cfg.get("data_root", "data/nuscenes")),
            version=str(d_cfg.get("version", "v1.0-mini")),
        )
        print("\n" + DriveGuardEvaluator.format_report(eval_report))

    return {
        "frames_processed": len(packets),
        "elapsed_seconds": round(elapsed_s, 2),
        "throughput_fps": round(fps_eff, 2),
        "critical_frames": critical_frames_count,
        "export_stats": stats,
        "output_root": str(exporter.root),
        "evaluation_report": eval_report.to_dict() if eval_report is not None else None,
    }


def main() -> None:
    """CLI entrypoint parsing command-line arguments for processing or evaluation."""
    parser = argparse.ArgumentParser(description="DriveGuard 3D: Monocular 4D Collision Risk Engine")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--source", type=str, default="nuscenes",
        help="'nuscenes', path to image directory (e.g. KITTI), or path to video (.mp4/.avi)"
    )
    parser.add_argument("--scene-idx", type=int, default=0, help="nuScenes scene index (default: 0)")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap total frames processed")
    parser.add_argument("--frame-skip", type=int, default=1, help="Frame stride for raw video inputs")
    parser.add_argument("--output", type=str, default=None, help="Output directory root")
    parser.add_argument("--yolo-model", type=str, default=None, help="Override YOLO weights (e.g., yolo11x-seg.pt)")
    parser.add_argument("--single-pass", action="store_true", help="Keep both models loaded simultaneously")
    parser.add_argument("--device", type=str, default=None, help="Force 'cuda' or 'cpu'")
    parser.add_argument("--evaluate", action="store_true", help="Run Phase 7 nuScenes evaluation after export")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate an existing output directory")
    args = parser.parse_args()

    if args.eval_only:
        cfg = load_config(args.config)
        d_cfg = cfg.get("dataset", {})
        out_root = args.output or cfg.get("storage", {}).get("output_root", "dataset_output")
        evaluator = DriveGuardEvaluator.from_config(cfg)
        report = evaluator.evaluate_from_directory(
            output_root=out_root,
            nusc_dataroot=str(d_cfg.get("data_root", "data/nuscenes")),
            version=str(d_cfg.get("version", "v1.0-mini")),
        )
        print(DriveGuardEvaluator.format_report(report))
        return

    run_pipeline(
        config_path=args.config,
        source=args.source,
        scene_idx=args.scene_idx,
        max_frames=args.max_frames,
        frame_skip=args.frame_skip,
        output_dir=args.output,
        yolo_model=args.yolo_model,
        two_pass=not args.single_pass,
        device=args.device,
        run_eval=args.evaluate,
    )


if __name__ == "__main__":
    main()
