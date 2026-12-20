"""Two-stage Kalman + IoU motion tracker (ByteTrack-style) with risk-aware lazy ReID triggers.

Core design:
- Frame-to-frame tracking uses ZERO image features (only 5 numbers per box: [x1, y1, x2, y2, score]),
  matching high-confidence detections first and recovering occluded low-confidence boxes second.
- ReID visual feature extraction is triggered ONLY on discrete risk or lifecycle events:
  1. Initial Confirmation: `TENTATIVE -> CONFIRMED` after `n_init` consecutive hits.
  2. Ambiguity Gating: Hungarian IoU match has a tight runner-up competitor (`margin < ambiguity_margin`).
  3. Split Event: A single tracked region splits into two neighboring boxes -> BOTH boxes trigger ReID.
  4. Crossing Exit Event: Two active tracks overlap (`IoU >= overlap_iou_thresh`) and then separate
     (`IoU <= overlap_exit_iou`) -> BOTH tracks trigger ReID verification upon separation.
  5. Long-Occlusion Recovery & Periodic Heartbeat: Track re-matched after `>= reid_verify_lost_frames`
     or every `reid_refresh_interval` confirmed hits -> triggers ReID to override drifted/morphed IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import numpy as np

from person_reid.config import TrackerConfig
from person_reid.detector import DetectionBatch
from person_reid.tracker.kalman import KalmanFilter
from person_reid.tracker.matching import associate_iou_with_ambiguity, box_iou_batch


class TrackState(IntEnum):
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4


@dataclass(slots=True)
class TrackOutput:
    """Immutable snapshot of a confirmed visible track for thread-safe rendering."""

    track_id: int
    person_id: int | None
    box_xyxy: np.ndarray
    score: float


class Track:
    """Single person trajectory managed by Kalman Filter + event-driven Global Person ID binding."""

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
        "is_overlapped",
        "pending_crossing_reid",
        "split_partner_id",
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
        split_partner_id: int | None = None,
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
        self.is_overlapped = False
        self.pending_crossing_reid = False
        self.split_partner_id = split_partner_id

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
        ambiguous: bool = False,
    ) -> bool:
        """Update Kalman state with matched detection. Returns True if track just became CONFIRMED."""
        just_confirmed = False
        prior_lost_frames = self.time_since_update - 1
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
                just_confirmed = True
        elif self.state in (TrackState.CONFIRMED, TrackState.LOST):
            self.state = TrackState.CONFIRMED
            self.confirmed_hits += 1
            if ambiguous:
                self.needs_reid = True
            if prior_lost_frames >= cfg.reid_verify_lost_frames:
                self.needs_reid = True
            elif (
                cfg.reid_refresh_interval > 0
                and self.confirmed_hits % cfg.reid_refresh_interval == 0
            ):
                self.needs_reid = True

        return just_confirmed

    def mark_missed(self, max_age: int) -> None:
        self.is_overlapped = False
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.DELETED
        elif self.time_since_update > max_age:
            self.state = TrackState.DELETED
        else:
            self.state = TrackState.LOST


class MotionTracker:
    """Two-stage geometric tracker producing active tracks & risk-aware lazy ReID candidates."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self.kf = KalmanFilter()
        self.tracks: list[Track] = []
        self._next_track_id = 1

    @staticmethod
    def _find_split_partner(
        new_box: np.ndarray,
        active_confirmed: list[Track],
        proximity_ratio: float,
    ) -> Track | None:
        """Detect if `new_box` just split out from a neighboring active confirmed track."""
        if proximity_ratio <= 0.0 or not active_confirmed:
            return None

        nx1, ny1, nx2, ny2 = float(new_box[0]), float(new_box[1]), float(new_box[2]), float(new_box[3])
        nw = max(1.0, nx2 - nx1)
        nh = max(1.0, ny2 - ny1)
        ncx = nx1 + 0.5 * nw

        best_partner: Track | None = None
        best_dist = float("inf")

        for trk in active_confirmed:
            tx1, ty1, tx2, ty2 = (
                float(trk.last_det_box[0]),
                float(trk.last_det_box[1]),
                float(trk.last_det_box[2]),
                float(trk.last_det_box[3]),
            )
            tw = max(1.0, tx2 - tx1)
            th = max(1.0, ty2 - ty1)
            tcx = tx1 + 0.5 * tw

            # Require substantial vertical alignment (standing side-by-side / separating)
            v_inter = max(0.0, min(ny2, ty2) - max(ny1, ty1))
            v_overlap = v_inter / min(nh, th)
            if v_overlap < 0.4:
                continue

            dx = abs(ncx - tcx)
            avg_w = 0.5 * (nw + tw)
            if dx <= proximity_ratio * avg_w and dx < best_dist:
                best_dist = dx
                best_partner = trk

        return best_partner

    def _update_crossing_overlap_states(self, active_confirmed: list[Track]) -> None:
        """Track pairwise box overlaps (Crossing Event) and trigger ReID upon clean separation."""
        n = len(active_confirmed)
        if n <= 1:
            for trk in active_confirmed:
                trk.is_overlapped = False
                if trk.pending_crossing_reid:
                    trk.needs_reid = True
                    trk.pending_crossing_reid = False
            return

        boxes = np.stack([t.last_det_box for t in active_confirmed], axis=0)
        iou_mat = box_iou_batch(boxes, boxes)
        np.fill_diagonal(iou_mat, 0.0)

        for idx, trk in enumerate(active_confirmed):
            max_peer_iou = float(np.max(iou_mat[idx]))
            if max_peer_iou >= self.cfg.overlap_iou_thresh:
                trk.is_overlapped = True
                trk.pending_crossing_reid = True
            else:
                trk.is_overlapped = False
                if trk.pending_crossing_reid and max_peer_iou <= self.cfg.overlap_exit_iou:
                    trk.needs_reid = True
                    trk.pending_crossing_reid = False

    def update(self, detections: DetectionBatch) -> tuple[list[Track], list[Track]]:
        """Advance tracker by one frame using pure geometry, returning `(active_tracks, reid_candidates)`."""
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

        # Stage 1: Match CONFIRMED + LOST tracks with high-score detections (+ Ambiguity Gating)
        pool_boxes = (
            np.stack([t.box_xyxy for t in confirmed_pool], axis=0)
            if confirmed_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_1, u_tracks_1, u_dets_high_1, ambig_1 = associate_iou_with_ambiguity(
            pool_boxes,
            high_boxes,
            self.cfg.match_iou_thresh,
            ambiguity_margin=self.cfg.ambiguity_margin,
        )
        for t_idx, d_idx in matches_1:
            confirmed_pool[t_idx].update(
                self.kf,
                high_boxes[d_idx],
                float(high_scores[d_idx]),
                float(high_margins[d_idx]),
                self.cfg,
                ambiguous=(t_idx in ambig_1),
            )

        # Stage 2: Match recently active CONFIRMED tracks (time_since_update == 1) with low-score boxes
        stage2_pool = [confirmed_pool[i] for i in u_tracks_1 if confirmed_pool[i].time_since_update == 1]
        still_lost_pool = [confirmed_pool[i] for i in u_tracks_1 if confirmed_pool[i].time_since_update > 1]

        stage2_boxes = (
            np.stack([t.box_xyxy for t in stage2_pool], axis=0)
            if stage2_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_2, u_tracks_2, _, ambig_2 = associate_iou_with_ambiguity(
            stage2_boxes,
            low_boxes,
            self.cfg.low_match_iou_thresh,
            ambiguity_margin=self.cfg.ambiguity_margin,
        )
        for t_idx, d_idx in matches_2:
            stage2_pool[t_idx].update(
                self.kf,
                low_boxes[d_idx],
                float(low_scores[d_idx]),
                float(low_margins[d_idx]),
                self.cfg,
                ambiguous=(t_idx in ambig_2),
            )

        for i in u_tracks_2:
            stage2_pool[i].mark_missed(self.cfg.max_age)
        for t in still_lost_pool:
            t.mark_missed(self.cfg.max_age)

        # Snapshot currently visible confirmed tracks before tentative confirmation / new births
        pre_existing_active = [
            t for t in self.tracks if t.state == TrackState.CONFIRMED and t.time_since_update == 0
        ]
        track_by_id = {t.track_id: t for t in pre_existing_active}

        # Stage 3: Match TENTATIVE tracks with remaining unmatched high-score detections
        rem_high_boxes = high_boxes[u_dets_high_1]
        rem_high_scores = high_scores[u_dets_high_1]
        rem_high_margins = high_margins[u_dets_high_1]

        tent_boxes = (
            np.stack([t.box_xyxy for t in tentative_pool], axis=0)
            if tentative_pool
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_3, u_tent, u_dets_high_2, _ = associate_iou_with_ambiguity(
            tent_boxes, rem_high_boxes, self.cfg.tentative_iou_thresh, ambiguity_margin=0.0
        )
        for t_idx, d_idx in matches_3:
            tent_trk = tentative_pool[t_idx]
            just_confirmed = tent_trk.update(
                self.kf,
                rem_high_boxes[d_idx],
                float(rem_high_scores[d_idx]),
                float(rem_high_margins[d_idx]),
                self.cfg,
            )
            # If this track originated from a Split Event, re-verify its partner simultaneously!
            if just_confirmed and tent_trk.split_partner_id is not None:
                partner = track_by_id.get(tent_trk.split_partner_id)
                if partner is not None:
                    partner.needs_reid = True
                tent_trk.split_partner_id = None

        for i in u_tent:
            tentative_pool[i].mark_missed(self.cfg.max_age)

        # Stage 4: Initiate new tracks & detect Split Events against neighboring active tracks
        for d_idx in u_dets_high_2:
            det_box = rem_high_boxes[d_idx]
            partner = self._find_split_partner(
                det_box, pre_existing_active, self.cfg.split_proximity_ratio
            )
            partner_id = None
            if partner is not None:
                partner.needs_reid = True
                partner_id = partner.track_id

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
                    split_partner_id=partner_id,
                )
            )
            self._next_track_id += 1

        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]

        active_tracks = [
            t for t in self.tracks if t.state == TrackState.CONFIRMED and t.time_since_update == 0
        ]

        # Stage 5: Update Crossing / Overlap states among active confirmed tracks
        self._update_crossing_overlap_states(active_tracks)

        # Stage 6: Collect ReID candidates
        # Defer re-verification while two boxes are actively overlapping (`is_overlapped=True`)
        # so mixed two-person crops neither cause false switches nor pollute EMA features;
        # as soon as they separate, `pending_crossing_reid` fires `needs_reid=True` on clean crops!
        reid_candidates: list[Track] = []
        for t in active_tracks:
            if not (t.needs_reid or t.person_id is None):
                continue
            # Defer feature extraction while two boxes are actively overlapping (`IoU >= overlap_iou_thresh`)
            # so half-occluded crops do not pollute the gallery; `pending_crossing_reid` fires immediately upon separation.
            if t.is_overlapped and t.confirmed_hits < 15:
                continue
            well_inside = t.last_edge_margin >= self.cfg.reid_min_edge_margin
            exceeded_grace = t.confirmed_hits >= self.cfg.reid_edge_grace_hits
            if well_inside or exceeded_grace:
                reid_candidates.append(t)

        return active_tracks, reid_candidates
