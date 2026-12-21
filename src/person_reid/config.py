"""Centralized dataclass configurations for all pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
import torch


FP16_ACCELERATOR_TYPES: frozenset[str] = frozenset({"cuda", "mps", "xpu"})


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto' via `torch.accelerator` (covering CUDA, ROCm, MPS, Intel XPU) or CPU."""
    if requested and requested != "auto":
        req_type = requested.partition(":")[0]
        if req_type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if req_type == "mps" and not torch.backends.mps.is_available():
            return torch.device("cpu")
        if req_type == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return torch.device("cpu")
        return torch.device(requested)

    # PyTorch >= 2.6 unified accelerator discovery (covers cuda, rocm/hip, mps, xpu, etc.)
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        if acc is not None:
            return torch.device(f"{acc.type}:0") if acc.type in {"cuda", "xpu"} and acc.index is None else acc

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def supports_fp16(device: torch.device) -> bool:
    """Return True if `device` natively accelerates FP16 (`cuda`, `rocm/cuda`, `mps`, `xpu`)."""
    return device.type in FP16_ACCELERATOR_TYPES


@dataclass(slots=True)
class DetectorConfig:
    """Configurable person detector (YOLO26/11/12/v10/v9/v8 & RT-DETR) configuration."""

    weights: str = "yolo26n.pt"
    img_size: int = 640
    conf_thres: float = 0.20
    iou_thres: float = 0.60
    min_box_area: float = 400.0


@dataclass(slots=True)
class TrackerConfig:
    """Pure-motion tracker (ByteTrack + Kalman) and event-triggered ReID gating configuration."""

    high_thresh: float = 0.50
    low_thresh: float = 0.20
    match_iou_thresh: float = 0.30
    low_match_iou_thresh: float = 0.50
    tentative_iou_thresh: float = 0.30
    n_init: int = 3
    max_age: int = 30
    ambiguity_margin: float = 0.10
    split_proximity_ratio: float = 1.20
    overlap_iou_thresh: float = 0.25
    overlap_exit_iou: float = 0.05
    reid_min_edge_margin: float = 8.0
    reid_edge_grace_hits: int = 5
    reid_verify_lost_frames: int = 15
    reid_refresh_interval: int = 60


@dataclass(slots=True)
class ReidConfig:
    """Configurable distilled foundation / lightweight ReID feature extractor configuration."""

    arch: str = "dinov2_vits14"
    weights_path: str | None = None
    weights_dir: str = "weights"
    pretrained: bool = True
    input_height: int | None = None
    input_width: int | None = None


@dataclass(slots=True)
class GalleryConfig:
    """Model-scoped dynamic Person ID feature gallery configuration."""

    max_cosine_dist: float | None = None
    ema_momentum: float = 0.85
    max_identities: int = 1000
    gallery_path: str | None = None
    persist_gallery: bool = True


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
    events_path: str | None = None
    camera_id: str | int | None = None
    session_gap_sec: float = 1.5


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    reid: ReidConfig = field(default_factory=ReidConfig)
    gallery: GalleryConfig = field(default_factory=GalleryConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
