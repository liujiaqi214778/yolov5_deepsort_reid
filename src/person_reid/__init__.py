"""Minimalist real-time person detection, motion tracking, ReID, and feature retrieval framework."""

from person_reid.config import (
    AppConfig,
    DetectorConfig,
    GalleryConfig,
    PipelineConfig,
    ReidConfig,
    TrackerConfig,
)

__version__ = "0.2.0"

__all__ = [
    "AppConfig",
    "DetectorConfig",
    "GalleryConfig",
    "PipelineConfig",
    "ReidConfig",
    "TrackerConfig",
    "__version__",
]
