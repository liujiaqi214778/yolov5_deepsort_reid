"""Event-triggered ReID model registry, GPU RoI feature extractor, and dynamic Person Gallery."""

from person_reid.reid.extractor import ReidExtractor
from person_reid.reid.gallery import PersonGallery
from person_reid.reid.models import REID_MODEL_REGISTRY, ReidModelSpec, build_reid_backbone
from person_reid.reid.osnet import OSNet, build_osnet

__all__ = [
    "OSNet",
    "PersonGallery",
    "REID_MODEL_REGISTRY",
    "ReidExtractor",
    "ReidModelSpec",
    "build_osnet",
    "build_reid_backbone",
]
