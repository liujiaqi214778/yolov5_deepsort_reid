"""Command-line interface for the real-time Detection, Tracking, ReID & Feature Retrieval pipeline."""

from __future__ import annotations

import argparse
import sys

from person_reid.config import (
    AppConfig,
    DetectorConfig,
    GalleryConfig,
    PipelineConfig,
    ReidConfig,
    TrackerConfig,
)
from person_reid.pipeline.runner import FramePipeline
from person_reid.reid.models import REID_MODEL_REGISTRY


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="realtime-detect-reid",
        description="Real-time person detection, pure-motion tracking, and risk-triggered ReID pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 1. Stream & Async Pipeline
    io_grp = parser.add_argument_group("Stream & Async Pipeline")
    io_grp.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input video file path, camera index ('0'), or RTSP/RTMP stream URL",
    )
    io_grp.add_argument("--device", type=str, default="auto", help="Compute device: auto, cuda:0, mps, xpu:0, cpu")
    io_grp.add_argument("--no-half", action="store_true", help="Disable FP16 inference on CUDA/ROCm/MPS/XPU")
    io_grp.add_argument("--vid-stride", type=int, default=1, help="Input frame sampling stride")
    io_grp.add_argument("--capture-queue-size", type=int, default=2, help="Bounded capture stage queue size")
    io_grp.add_argument("--sink-queue-size", type=int, default=2, help="Bounded output stage queue size")
    io_grp.add_argument("--display", action="store_true", help="Preview real-time annotated video window")
    io_grp.add_argument("--save-path", type=str, default=None, help="Output MP4 path (e.g., outputs/result.mp4)")
    io_grp.add_argument("--rtsp-push", type=str, default=None, help="FFmpeg RTSP/RTMP destination URL")
    io_grp.add_argument(
        "--pace",
        choices=["auto", "on", "off"],
        default="auto",
        help="Playback frame rate pacing for local video files",
    )
    io_grp.add_argument("--show-det-boxes", action="store_true", help="Overlay raw grey detector boxes for debugging")
    io_grp.add_argument("--log-interval", type=int, default=100, help="Console telemetry print interval (0=quiet)")
    io_grp.add_argument(
        "--events-path",
        type=str,
        default="outputs/events.jsonl",
        help="Incremental JSONL file recording 'person_id - time_range - camera_id' entries",
    )
    io_grp.add_argument(
        "--no-events",
        action="store_true",
        help="Disable incremental structured presence event logging",
    )
    io_grp.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Camera identifier for event entries (default: 0 for local video files, index/URL for live streams)",
    )
    io_grp.add_argument(
        "--session-gap",
        type=float,
        default=1.5,
        help="Absence threshold in seconds to close and flush an active person presence interval",
    )

    # 2. Object Detector
    det_grp = parser.add_argument_group("Object Detector (YOLO Family & RT-DETR)")
    det_grp.add_argument(
        "--detector-weights",
        "--yolo-weights",
        dest="detector_weights",
        type=str,
        default="yolo26n.pt",
        help="Ultralytics detector weights (e.g. yolo26n.pt, yolo11s.pt, yolo12s.pt, yolov10n.pt, rtdetr-l.pt)",
    )
    det_grp.add_argument("--img-size", type=int, default=640, help="Detector inference resolution")
    det_grp.add_argument("--conf-thres", type=float, default=0.20, help="Detector floor confidence (feeds low-score stage)")
    det_grp.add_argument("--iou-thres", type=float, default=0.60, help="Detector NMS IoU threshold")
    det_grp.add_argument("--min-box-area", type=float, default=400.0, help="Minimum person box pixel area")

    # 3. Motion Tracker & Event Triggers
    trk_grp = parser.add_argument_group("Motion Tracker & Event-Triggered ReID")
    trk_grp.add_argument("--high-thresh", type=float, default=0.50, help="Stage-1 primary association & track birth score threshold")
    trk_grp.add_argument("--low-thresh", type=float, default=None, help="Stage-2 occlusion recovery floor score (defaults to --conf-thres)")
    trk_grp.add_argument("--match-iou-thresh", type=float, default=0.30, help="Stage-1 primary IoU matching threshold")
    trk_grp.add_argument("--low-match-iou-thresh", type=float, default=0.50, help="Stage-2 low-score IoU matching threshold")
    trk_grp.add_argument("--tentative-iou-thresh", type=float, default=0.30, help="Stage-3 tentative track IoU threshold")
    trk_grp.add_argument("--n-init", type=int, default=3, help="Consecutive hits before confirming track & triggering initial ReID")
    trk_grp.add_argument("--max-age", type=int, default=30, help="Max missed frames before expiring local motion track")
    trk_grp.add_argument("--ambiguity-margin", type=float, default=0.10, help="Ambiguity Gating min IoU gap (best - second_best); <margin triggers ReID (0=off)")
    trk_grp.add_argument("--split-proximity", type=float, default=1.20, help="Split Event center distance ratio (in box widths) triggering dual-box ReID (0=off)")
    trk_grp.add_argument("--overlap-iou", type=float, default=0.25, help="Crossing Event pairwise IoU marking two tracks as overlapped")
    trk_grp.add_argument("--overlap-exit-iou", type=float, default=0.05, help="Crossing Event separation IoU threshold triggering post-crossing ReID")
    trk_grp.add_argument("--reid-verify-lost", type=int, default=15, help="Lost frames threshold requiring ReID verification upon re-match")
    trk_grp.add_argument("--reid-refresh", type=int, default=60, help="Periodic Heartbeat ReID re-verification interval in frames (0=off)")
    trk_grp.add_argument("--reid-edge-margin", type=float, default=8.0, help="Min pixel margin from frame border for clean ReID crop")
    trk_grp.add_argument("--reid-edge-grace", type=int, default=5, help="Max confirmed frames to wait near frame border before forcing ReID")

    # 4. ReID Feature Extractor
    reid_grp = parser.add_argument_group("ReID Feature Extractor (Distilled Foundation & Lightweight Models)")
    preset_names = ", ".join(REID_MODEL_REGISTRY.keys())
    reid_grp.add_argument(
        "--reid-arch",
        "--reid-model",
        dest="reid_arch",
        type=str,
        default="dinov2_vits14",
        help=f"ReID backbone key ({preset_names}) or 'timm:<hf_model_name>'",
    )
    reid_grp.add_argument(
        "--reid-weights",
        type=str,
        default=None,
        help="Optional custom ReID checkpoint (.pth or dynamic-batch .onnx)",
    )
    reid_grp.add_argument(
        "--weights-dir",
        type=str,
        default="weights",
        help="Base directory storing per-model weights and model-scoped gallery.npz",
    )
    reid_grp.add_argument("--reid-height", type=int, default=None, help="Optional ReID input height override")
    reid_grp.add_argument("--reid-width", type=int, default=None, help="Optional ReID input width override")

    # 5. Feature Retrieval & Gallery
    gal_grp = parser.add_argument_group("Feature Retrieval & Dynamic Gallery")
    gal_grp.add_argument(
        "--max-cosine-dist",
        type=float,
        default=None,
        help="Max cosine distance (1 - sim) for gallery match (default: model-calibrated threshold)",
    )
    gal_grp.add_argument("--ema-momentum", type=float, default=0.85, help="EMA smoothing factor when updating matched gallery features")
    gal_grp.add_argument("--max-identities", type=int, default=1000, help="Maximum persons retained in dynamic gallery (LRU eviction)")
    gal_grp.add_argument(
        "--gallery-path",
        type=str,
        default=None,
        help="Explicit .npz gallery path override (default: <weights-dir>/reid/<reid-arch>/gallery.npz)",
    )
    gal_grp.add_argument(
        "--no-persist-gallery",
        action="store_true",
        help="Disable automatic startup load and shutdown save of the model-scoped gallery",
    )

    return parser


def args_to_config(args: argparse.Namespace) -> AppConfig:
    pace_map = {"auto": None, "on": True, "off": False}
    low_thresh = args.low_thresh if args.low_thresh is not None else args.conf_thres
    return AppConfig(
        detector=DetectorConfig(
            weights=args.detector_weights,
            img_size=args.img_size,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            min_box_area=args.min_box_area,
        ),
        tracker=TrackerConfig(
            high_thresh=args.high_thresh,
            low_thresh=low_thresh,
            match_iou_thresh=args.match_iou_thresh,
            low_match_iou_thresh=args.low_match_iou_thresh,
            tentative_iou_thresh=args.tentative_iou_thresh,
            n_init=args.n_init,
            max_age=args.max_age,
            ambiguity_margin=args.ambiguity_margin,
            split_proximity_ratio=args.split_proximity,
            overlap_iou_thresh=args.overlap_iou,
            overlap_exit_iou=args.overlap_exit_iou,
            reid_min_edge_margin=args.reid_edge_margin,
            reid_edge_grace_hits=args.reid_edge_grace,
            reid_verify_lost_frames=args.reid_verify_lost,
            reid_refresh_interval=args.reid_refresh,
        ),
        reid=ReidConfig(
            arch=args.reid_arch,
            weights_path=args.reid_weights,
            weights_dir=args.weights_dir,
            pretrained=True,
            input_height=args.reid_height,
            input_width=args.reid_width,
        ),
        gallery=GalleryConfig(
            max_cosine_dist=args.max_cosine_dist,
            ema_momentum=args.ema_momentum,
            max_identities=args.max_identities,
            gallery_path=args.gallery_path,
            persist_gallery=not args.no_persist_gallery,
        ),
        pipeline=PipelineConfig(
            source=args.source,
            device=args.device,
            half=not args.no_half,
            vid_stride=args.vid_stride,
            capture_queue_size=args.capture_queue_size,
            sink_queue_size=args.sink_queue_size,
            pace_playback=pace_map[args.pace],
            display=args.display,
            save_path=args.save_path,
            rtsp_push_url=args.rtsp_push,
            show_det_boxes=args.show_det_boxes,
            log_interval=args.log_interval,
            events_path=None if args.no_events else args.events_path,
            camera_id=args.camera_id,
            session_gap_sec=args.session_gap,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = args_to_config(args)

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(
        f"[Init] Source={cfg.pipeline.source} | Device={cfg.pipeline.device} | "
        f"Detector={cfg.detector.weights} | ReID={cfg.reid.weights_path or cfg.reid.arch} | "
        f"GIL={'enabled' if gil_enabled else 'disabled (free-threaded)'}",
        flush=True,
    )

    pipeline = FramePipeline(cfg)
    stats = pipeline.run()

    print(
        f"[Done] Processed={stats.processed_frames} frames in {stats.elapsed_sec:.2f}s "
        f"({stats.avg_fps:.1f} FPS) | Unique Persons={stats.unique_person_ids} | "
        f"Events={stats.emitted_events} | "
        f"ReID Triggered={stats.reid_triggered_frames}/{stats.processed_frames} frames "
        f"(Skipped {stats.reid_skip_ratio * 100:.1f}%, {stats.reid_extracted_boxes} crops) | "
        f"Dropped Live Frames={stats.dropped_input_frames}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
