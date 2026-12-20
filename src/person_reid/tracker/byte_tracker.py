"""Two-stage Kalman + IoU motion tracker (ByteTrack-style) with lazy ReID triggering.

Core design:
- Frame-to-frame continuity relies strictly on fast geometric motion matching
  (high-confidence boxes first, low-confidence occluded boxes second).
- ReID feature extraction is NEVER executed on normal frames; instead, tracks emit
  an explicit `needs_reid` event only upon initial confirmation (`TENTATIVE -> CONFIRMED`),
  re-association after prolonged occlusion, or optional periodic refresh.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import numpy as np

from person_reid.config import TrackerConfig
from person_reid.detector import DetectionBatch
from person_reid.tracker.kalman import KalmanFilter
from person_reid.tracker.matching import associate_iou


class TrackState(IntEnum):
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4


@dataclass(slots=True)
class TrackOutput:
    """Immutable snapshot of a confirmed visible track for rendering/downstream."""

    track_id: int
    person_id: int | None
    box_xyxy: np.ndarray
    score: float


class Track:
    """Single person trajectory managed by Kalman Filter + Global Person ID binding."""

    __slots__ = (
        "track_id",
        "person_id",
        "mean",
        "covariance",
        "state",
        "hits",
        "age",
        "time_since_update",
        "needs_reid",
        "confirmed_hits",
        "last_det_box",
        "last_det_score",
        "last_edge_margin",
    )

    def __init__(
        self,
        track_id: int,
        mean: np.ndarray,
        covariance: np.ndarray,
        det_box: np.ndarray,
        det_score: float,
        edge_margin: float,
        n_init: int,
    ) -> None:
        self.track_id = track_id
        self.person_id: int | None = None
        self.mean = mean
        self.covariance = covariance
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed_hits = 0
        self.last_det_box = det_box.copy()
        self.last_det_score = float(det_score)
        self.last_edge_margin = float(edge_margin)

        if n_init <= 1:
            self.state = TrackState.CONFIRMED
            self.confirmed_hits = 1
            self.needs_reid = True
        else:
            self.state = TrackState.TENTATIVE
            self.needs_reid = False

    @property
    def box_xyxy(self) -> np.ndarray:
        return KalmanFilter.xyah_to_xyxy(self.mean[:4])

    def predict(self, kf: KalmanFilter) -> None:
        mean = self.mean
        if self.state != TrackState.CONFIRMED and self.time_since_update > 0:
            # Zero vertical/height velocity drift while occluded
            mean = mean.copy()
            mean[7] = 0.0
        self.mean, self.covariance = kf.predict(mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(
        self,
        kf: KalmanFilter,
        det_box: np.ndarray,
        det_score: float,
        edge_margin: float,
        cfg: TrackerConfig,
    ) -> None:
        prior_lost_frames = self.time_since_update - 1  # >0 if previously missed frames
        self.mean, self.covariance = kf.update(
            self.mean, self.covariance, KalmanFilter.xyxy_to_xyah(det_box)
        )
        self.last_det_box = det_box.copy()
        self.last_det_score = float(det_score)
        self.last_edge_margin = float(edge_margin)
        self.hits += 1
        self.time_since_update = 0

        if self.state == TrackState.TENTATIVE:
            if self.hits >= cfg.n_init:
                self.state = TrackState.CONFIRMED
                self.confirmed_hits = 1
                self.needs_reid = True
        elif self.state in (TrackState.CONFIRMED, TrackState.LOST):
            self.state = TrackState.CONFIRMED
            self.confirmed_hits += 1
            # Re-verify identity if re-matched after long occlusion
            if prior_lost_frames >= cfg.reid_verify_lost_frames:
                self.needs_reid = True
            elif (
                cfg.reid_refresh_interval > 0
                and self.confirmed_hits % cfg.reid_refresh_interval == 0
            ):
                self.needs_reid = True

    def mark_missed(self, max_age: int) -> None:
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.DELETED
        elif self.time_since_update > max_age:
            self.state = TrackState.DELETED
        else:
            self.state = TrackState.LOST


class MotionTracker:
    """Two-stage geometric tracker producing active tracks & lazy ReID query candidates."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self.kf = KalmanFilter()
        self.tracks: list[Track] = []
        self._next_track_id = 1

    def update(self, detections: DetectionBatch) -> tuple[list[Track], list[Track]]:
        """Advance tracker by one frame without running any neural network.

        Returns:
            active_tracks: Confirmed tracks updated on the current frame.
            reid_candidates: Subset of `active_tracks` requiring ReID extraction & gallery lookup.
        """
        # 1. Kalman predict all existing tracks
        for t in self.tracks:
            t.predict(self.kf)

        boxes = detections.boxes_xyxy
        scores = detections.scores
        margins = detections.edge_margins

        high_mask = scores >= self.cfg.high_thresh
        low_mask = (scores >= self.cfg.low_thresh) & (~high_mask)

        high_boxes, high_scores, high_margins = boxes[high_mask], scores[high_mask], margins[high_mask]
        low_boxes, low_scores, low_margins = boxes[low_mask], scores[low_mask], margins[low_mask]

        confirmed_pool = [t for t in self.tracks if t.state in (TrackState.CONFIRMED, TrackState.LOST)]
        tentative_pool = [t for t in self.tracks if t.state == TrackState.TENTATIVE]

        # 2. Stage 1: Match CONFIRMED + LOST tracks with high-score detections
        pool_boxes = (
            np.stack([t.box_xyxy for t in confirmed_pool], axis=0)
            if confirmed_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_1, u_tracks_1, u_dets_high_1 = associate_iou(
            pool_boxes, high_boxes, self.cfg.match_iou_thresh
        )
        for t_idx, d_idx in matches_1:
            confirmed_pool[t_idx].update(
                self.kf, high_boxes[d_idx], float(high_scores[d_idx]), float(high_margins[d_idx]), self.cfg
            )

        # 3. Stage 2: Match recently active CONFIRMED tracks (time_since_update == 1) with low-score boxes
        stage2_pool = [confirmed_pool[i] for i in u_tracks_1 if confirmed_pool[i].time_since_update == 1]
        still_lost_pool = [confirmed_pool[i] for i in u_tracks_1 if confirmed_pool[i].time_since_update > 1]

        stage2_boxes = (
            np.stack([t.box_xyxy for t in stage2_pool], axis=0)
            if stage2_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_2, u_tracks_2, _ = associate_iou(
            stage2_boxes, low_boxes, self.cfg.low_match_iou_thresh
        )
        for t_idx, d_idx in matches_2:
            stage2_pool[t_idx].update(
                self.kf, low_boxes[d_idx], float(low_scores[d_idx]), float(low_margins[d_idx]), self.cfg
            )

        for i in u_tracks_2:
            stage2_pool[i].mark_missed(self.cfg.max_age)
        for t in still_lost_pool:
            t.mark_missed(self.cfg.max_age)

        # 4. Stage 3: Match TENTATIVE tracks with remaining unmatched high-score detections
        rem_high_boxes = high_boxes[u_dets_high_1]
        rem_high_scores = high_scores[u_dets_high_1]
        rem_high_margins = high_margins[u_dets_high_1]

        tent_boxes = (
            np.stack([t.box_xyxy for t in tentative_pool], axis=0)
            if tentative_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_3, u_tent, u_dets_high_2 = associate_iou(
            tent_boxes, rem_high_boxes, self.cfg.tentative_iou_thresh
        )
        for t_idx, d_idx in matches_3:
            tentative_pool[t_idx].update(
                self.kf,
                rem_high_boxes[d_idx],
                float(rem_high_scores[d_idx]),
                float(rem_high_margins[d_idx]),
                self.cfg,
            )
        for i in u_tent:
            tentative_pool[i].mark_missed(self.cfg.max_age)

        # 5. Initiate new tracks from unmatched high-score detections
        for d_idx in u_dets_high_2:
            det_box = rem_high_boxes[d_idx]
            mean, cov = self.kf.initiate(KalmanFilter.xyxy_to_xyah(det_box))
            self.tracks.append(
                Track(
                    track_id=self._next_track_id,
                    mean=mean,
                    covariance=cov,
                    det_box=det_box,
                    det_score=float(rem_high_scores[d_idx]),
                    edge_margin=float(rem_high_margins[d_idx]),
                    n_init=self.cfg.n_init,
                )
            )
            self._next_track_id += 1

        # Prune deleted tracks
        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]

        # 6. Collect visible confirmed tracks and determine lazy ReID candidates
        active_tracks = [
            t for t in self.tracks if t.state == TrackState.CONFIRMED and t.time_since_update == 0
        ]
        reid_candidates: list[Track] = []
        for t in active_tracks:
            if not (t.needs_reid or t.person_id is None):
                continue
            # Prefer clean full-body crops inside frame borders; fall back after grace period
            well_inside = t.last_edge_margin >= self.cfg.reid_min_edge_margin
            exceeded_grace = t.confirmed_hits >= self.cfg.reid_edge_grace_hits
            if well_inside or exceeded_grace:
                reid_candidates.append(t)

        return active_tracks, reid_candidates
