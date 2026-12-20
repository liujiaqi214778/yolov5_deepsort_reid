"""Command-line interface for the real-time Person Detection, Tracking, ReID & Feature Retrieval pipeline."""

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="realtime-detect-reid",
        description="Real-time detection, motion tracking, and event-triggered ReID pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Stream / Pipeline I/O
    io_grp = parser.add_argument_group("Stream & Pipeline I/O")
    io_grp.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input video file path, camera index ('0'), or RTSP/RTMP stream URL",
    )
    io_grp.add_argument("--device", type=str, default="auto", help="Compute device: auto, cuda:0, mps, cpu")
    io_grp.add_argument("--no-half", action="store_true", help="Disable FP16 inference on CUDA")
    io_grp.add_argument("--vid-stride", type=int, default=1, help="Input frame sampling stride")
    io_grp.add_argument("--display", action="store_true", help="Preview real-time annotated video window")
    io_grp.add_argument("--save-path", type=str, default=None, help="Output MP4 path (e.g., outputs/result.mp4)")
    io_grp.add_argument("--rtsp-push", type=str, default=None, help="FFmpeg RTSP/RTMP destination URL")
    io_grp.add_argument(
        "--pace",
        choices=["auto", "on", "off"],
        default="auto",
        help="Playback frame rate pacing for local video files",
    )
    io_grp.add_argument("--show-det-boxes", action="store_true", help="Overlay raw grey YOLO boxes for debugging")
    io_grp.add_argument("--log-interval", type=int, default=100, help="Console telemetry print interval (0=quiet)")

    # Detector
    det_grp = parser.add_argument_group("YOLO Detector")
    det_grp.add_argument("--yolo-weights", type=str, default="yolo26n.pt", help="Ultralytics YOLO weights path/name")
    det_grp.add_argument("--img-size", type=int, default=640, help="YOLO inference resolution")
    det_grp.add_argument("--conf-thres", type=float, default=0.20, help="Detector floor confidence (feeds low-score stage)")
    det_grp.add_argument("--iou-thres", type=float, default=0.60, help="Detector NMS IoU threshold")
    det_grp.add_argument("--min-box-area", type=float, default=400.0, help="Minimum person box pixel area")

    # Motion Tracker
    trk_grp = parser.add_argument_group("Motion Tracker & Lazy ReID Trigger")
    trk_grp.add_argument("--high-thresh", type=float, default=0.50, help="Primary track association confidence threshold")
    trk_grp.add_argument("--n-init", type=int, default=3, help="Consecutive hits required before confirming track & triggering ReID")
    trk_grp.add_argument("--max-age", type=int, default=30, help="Max missed frames before expiring local motion track")
    trk_grp.add_argument("--reid-verify-lost", type=int, default=15, help="Lost frames threshold requiring ReID verification on re-match")
    trk_grp.add_argument("--reid-refresh", type=int, default=0, help="Optional periodic ReID refresh interval in frames (0=disabled)")

    # ReID & Gallery
    reid_grp = parser.add_argument_group("ReID Extractor & Dynamic Person Gallery")
    reid_grp.add_argument(
        "--reid-arch",
        type=str,
        default="osnet_x1_0",
        choices=["osnet_x0_25", "osnet_x0_5", "osnet_x0_75", "osnet_x1_0"],
        help="Built-in OSNet architecture scale",
    )
    reid_grp.add_argument(
        "--reid-weights",
        type=str,
        default=None,
        help="Optional custom ReID checkpoint (.pth, .ts/.torchscript, or .onnx)",
    )
    reid_grp.add_argument("--max-cosine-dist", type=float, default=0.32, help="Max cosine distance (1 - sim) for gallery identity match")
    reid_grp.add_argument("--ema-momentum", type=float, default=0.85, help="EMA momentum when updating matched gallery features")
    reid_grp.add_argument("--max-identities", type=int, default=1000, help="Maximum persons retained in dynamic gallery")
    reid_grp.add_argument("--gallery-path", type=str, default=None, help="Optional .npz path to load/save persistent person gallery")

    return parser


def args_to_config(args: argparse.Namespace) -> AppConfig:
    pace_map = {"auto": None, "on": True, "off": False}
    return AppConfig(
        detector=DetectorConfig(
            weights=args.yolo_weights,
            img_size=args.img_size,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            min_box_area=args.min_box_area,
        ),
        tracker=TrackerConfig(
            high_thresh=args.high_thresh,
            low_thresh=args.conf_thres,
            n_init=args.n_init,
            max_age=args.max_age,
            reid_verify_lost_frames=args.reid_verify_lost,
            reid_refresh_interval=args.reid_refresh,
        ),
        reid=ReidConfig(
            arch=args.reid_arch,
            weights_path=args.reid_weights,
            pretrained=True,
        ),
        gallery=GalleryConfig(
            max_cosine_dist=args.max_cosine_dist,
            ema_momentum=args.ema_momentum,
            max_identities=args.max_identities,
            gallery_path=args.gallery_path,
        ),
        pipeline=PipelineConfig(
            source=args.source,
            device=args.device,
            half=not args.no_half,
            vid_stride=args.vid_stride,
            pace_playback=pace_map[args.pace],
            display=args.display,
            save_path=args.save_path,
            rtsp_push_url=args.rtsp_push,
            show_det_boxes=args.show_det_boxes,
            log_interval=args.log_interval,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = args_to_config(args)

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(
        f"[Init] Source={cfg.pipeline.source} | Device={cfg.pipeline.device} | "
        f"YOLO={cfg.detector.weights} | ReID={cfg.reid.weights_path or cfg.reid.arch} | "
        f"GIL={'enabled' if gil_enabled else 'disabled (free-threaded)'}"
    )

    pipeline = FramePipeline(cfg)
    stats = pipeline.run()

    print(
        f"[Done] Processed={stats.processed_frames} frames in {stats.elapsed_sec:.2f}s "
        f"({stats.avg_fps:.1f} FPS) | Unique Persons={stats.unique_person_ids} | "
        f"ReID Triggered={stats.reid_triggered_frames}/{stats.processed_frames} frames "
        f"(Skipped {stats.reid_skip_ratio * 100:.1f}%, {stats.reid_extracted_boxes} crops) | "
        f"Dropped Live Frames={stats.dropped_input_frames}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
