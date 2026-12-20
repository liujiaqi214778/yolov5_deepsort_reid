"""Vectorized IoU cost computation and Hungarian linear assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix (M, N) between two [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0).astype(np.float32)


def associate_iou(
    track_boxes: np.ndarray,
    det_boxes: np.ndarray,
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match tracks to detections via Hungarian algorithm on (1 - IoU) cost."""
    num_tracks, num_dets = len(track_boxes), len(det_boxes)
    if num_tracks == 0 or num_dets == 0:
        return [], list(range(num_tracks)), list(range(num_dets))

    iou_mat = box_iou_batch(track_boxes, det_boxes)
    cost_mat = 1.0 - iou_mat
    max_cost = 1.0 - iou_thresh

    row_ind, col_ind = linear_sum_assignment(cost_mat)

    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if cost_mat[r, c] <= max_cost:
            matches.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_tracks = [i for i in range(num_tracks) if i not in matched_rows]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_cols]
    return matches, unmatched_tracks, unmatched_dets
