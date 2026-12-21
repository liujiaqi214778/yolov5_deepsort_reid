"""Ultralytics YOLO person detector wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from person_reid.config import DetectorConfig, supports_fp16


@dataclass(slots=True)
class DetectionBatch:
    """Filtered person detections for a single video frame."""

    boxes_xyxy: np.ndarray  # (N, 4) float32 [x1, y1, x2, y2]
    scores: np.ndarray      # (N,) float32
    edge_margins: np.ndarray  # (N,) float32 min distance to image border

    def __len__(self) -> int:
        return len(self.scores)

    @classmethod
    def empty(cls) -> DetectionBatch:
        return cls(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            edge_margins=np.empty((0,), dtype=np.float32),
        )


def compute_edge_margins(boxes_xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    """Compute minimum pixel margin from each [x1, y1, x2, y2] box to frame edges."""
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.float32)
    left = boxes_xyxy[:, 0]
    top = boxes_xyxy[:, 1]
    right = width - boxes_xyxy[:, 2]
    bottom = height - boxes_xyxy[:, 3]
    return np.minimum(np.minimum(left, top), np.minimum(right, bottom)).astype(np.float32)


class PersonDetector:
    """Modern person detector supporting YOLO (YOLO26/11/12/v10/v9/v8) and RT-DETR."""

    PERSON_CLASS_ID = 0

    def __init__(self, cfg: DetectorConfig, device: torch.device, half: bool = True) -> None:
        from pathlib import Path
        from ultralytics import RTDETR, YOLO
        from ultralytics.cfg import get_cfg

        self.cfg = cfg
        self.device = device
        self.use_half = bool(half and supports_fp16(device))
        stem = Path(cfg.weights).stem.lower()
        self.model = RTDETR(cfg.weights) if stem.startswith("rtdetr") else YOLO(cfg.weights)
        # Ultralytics >= 8.4 replaced the deprecated `half=True` flag with the unified `quantize`
        # (16 = FP16) argument; older releases only understand `half`.
        self._fp16_arg = "quantize" if "quantize" in vars(get_cfg()) else "half"

    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        """Run person detection on a BGR frame."""
        height, width = frame_bgr.shape[:2]
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.cfg.img_size,
            conf=self.cfg.conf_thres,
            iou=self.cfg.iou_thres,
            classes=[self.PERSON_CLASS_ID],
            device=str(self.device),
            **({self._fp16_arg: 16} if self.use_half else {}),
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return DetectionBatch.empty()

        boxes_obj = results[0].boxes
        boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)

        # Clamp to image bounds and filter tiny noisy boxes
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = areas >= self.cfg.min_box_area
        if not np.any(keep):
            return DetectionBatch.empty()

        boxes = boxes[keep]
        scores = scores[keep]
        margins = compute_edge_margins(boxes, width=width, height=height)
        return DetectionBatch(boxes_xyxy=boxes, scores=scores, edge_margins=margins)
