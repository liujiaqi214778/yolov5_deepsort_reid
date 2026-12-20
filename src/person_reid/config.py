"""Centralized dataclass configurations for all pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA, Apple MPS, or CPU."""
    if requested and requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        if requested == "mps" and not torch.backends.mps.is_available():
            return torch.device("cpu")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(slots=True)
class DetectorConfig:
    """YOLO person detector configuration."""

    weights: str = "yolo26n.pt"
    img_size: int = 640
    conf_thres: float = 0.20
    iou_thres: float = 0.60
    min_box_area: float = 400.0


@dataclass(slots=True)
class TrackerConfig:
    """Frame-to-frame motion tracker (ByteTrack two-stage Kalman + IoU) configuration."""

    high_thresh: float = 0.50
    low_thresh: float = 0.20
    match_iou_thresh: float = 0.30
    low_match_iou_thresh: float = 0.50
    tentative_iou_thresh: float = 0.30
    n_init: int = 3
    max_age: int = 30
    reid_min_edge_margin: float = 8.0
    reid_edge_grace_hits: int = 5
    reid_verify_lost_frames: int = 15
    reid_refresh_interval: int = 0


@dataclass(slots=True)
class ReidConfig:
    """Event-triggered ReID feature extractor configuration."""

    arch: str = "osnet_x1_0"
    weights_path: str | None = None
    pretrained: bool = True
    input_height: int = 256
    input_width: int = 128


@dataclass(slots=True)
class GalleryConfig:
    """Dynamic open-set Person ID feature gallery configuration."""

    max_cosine_dist: float = 0.32
    ema_momentum: float = 0.85
    max_identities: int = 1000
    gallery_path: str | None = None


@dataclass(slots=True)
class PipelineConfig:
    """Async 3-stage video stream pipeline and frame rate pacing configuration."""

    source: str = "0"
    device: str = "auto"
    half: bool = True
    vid_stride: int = 1
    capture_queue_size: int = 2
    sink_queue_size: int = 2
    pace_playback: bool | None = None
    drop_late_frames: bool = False
    display: bool = False
    save_path: str | None = None
    rtsp_push_url: str | None = None
    show_det_boxes: bool = False
    log_interval: int = 100


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    reid: ReidConfig = field(default_factory=ReidConfig)
    gallery: GalleryConfig = field(default_factory=GalleryConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
