"""Unit and end-to-end integration tests for the Person ReID async pipeline."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from person_reid.config import (
    AppConfig,
    GalleryConfig,
    PipelineConfig,
    ReidConfig,
    TrackerConfig,
)
from person_reid.detector import DetectionBatch, compute_edge_margins
from person_reid.pipeline.pacer import FramePacer, is_live_source
from person_reid.pipeline.runner import FramePipeline
from person_reid.reid.extractor import ReidExtractor
from person_reid.reid.gallery import PersonGallery
from person_reid.tracker.byte_tracker import MotionTracker


class SyntheticDetector:
    """Deterministic detector stub returning scripted boxes per frame."""

    def __init__(self, script: list[list[tuple[list[float], float]]], width: int = 640, height: int = 480) -> None:
        self.script = script
        self.width = width
        self.height = height
        self.idx = 0

    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        if self.idx >= len(self.script) or not self.script[self.idx]:
            self.idx += 1
            return DetectionBatch.empty()
        items = self.script[self.idx]
        self.idx += 1
        boxes = np.array([b for b, _ in items], dtype=np.float32)
        scores = np.array([s for _, s in items], dtype=np.float32)
        margins = compute_edge_margins(boxes, self.width, self.height)
        return DetectionBatch(boxes_xyxy=boxes, scores=scores, edge_margins=margins)


class ColorSignatureExtractor:
    """Deterministic extractor deriving L2-normalized 16-D embeddings from box region color."""

    def __init__(self) -> None:
        self.calls = 0
        self.crops_extracted = 0

    def extract(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> torch.Tensor:
        self.calls += 1
        self.crops_extracted += len(boxes_xyxy)
        vecs = []
        for x1, y1, x2, y2 in boxes_xyxy.astype(int):
            patch = frame_bgr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
            mean_bgr = patch.mean(axis=(0, 1)) if patch.size else np.zeros(3)
            v = np.zeros(16, dtype=np.float32)
            v[:3] = mean_bgr / 255.0 + 1e-3
            vecs.append(v)
        t = torch.from_numpy(np.stack(vecs, axis=0))
        return F.normalize(t, p=2, dim=1)


def test_lazy_reid_trigger_and_long_term_reentry_recovery() -> None:
    """Verify ReID runs ONLY on confirmation events and recovers ID after track expiry."""
    # Frames 0..9: Person A (pure Blue) & Person B (pure Red) walk smoothly
    # Frames 10..17: Person A leaves scene completely (> max_age=4 -> local track deleted!)
    # Frames 18..27: Person A re-enters at a distant location -> new track_id, must recover person_id=1!
    script: list[list[tuple[list[float], float]]] = []
    for f in range(28):
        dets: list[tuple[list[float], float]] = []
        # Person B stays throughout frames 0..27
        bx = 350 + f * 2
        dets.append(([bx, 100, bx + 60, 260], 0.88))
        # Person A present in 0..9, gone in 10..17, re-enters at x=80 in 18..27
        if f < 10:
            ax = 50 + f * 4
            dets.append(([ax, 110, ax + 60, 270], 0.91))
        elif f >= 18:
            ax = 80 + (f - 18) * 4
            dets.append(([ax, 120, ax + 60, 280], 0.90))
        script.append(dets)

    cfg = AppConfig(
        tracker=TrackerConfig(n_init=3, max_age=4, high_thresh=0.5, low_thresh=0.2),
        gallery=GalleryConfig(max_cosine_dist=0.15, ema_momentum=0.85),
        pipeline=PipelineConfig(device="cpu"),
    )
    det = SyntheticDetector(script)
    ext = ColorSignatureExtractor()
    gal = PersonGallery(cfg.gallery, device=torch.device("cpu"))
    trk = MotionTracker(cfg.tracker)
    pipe = FramePipeline(cfg, detector=det, tracker=trk, extractor=ext, gallery=gal)  # type: ignore[arg-type]

    person_a_initial_pid: int | None = None
    person_a_initial_tid: int | None = None
    person_a_reentry_pid: int | None = None
    person_a_reentry_tid: int | None = None

    for f in range(28):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        # Paint Person B red, Person A blue
        bx = 350 + f * 2
        canvas[100:260, bx : bx + 60] = (10, 20, 240)
        if f < 10:
            ax = 50 + f * 4
            canvas[110:270, ax : ax + 60] = (240, 20, 10)
        elif f >= 18:
            ax = 80 + (f - 18) * 4
            canvas[120:280, ax : ax + 60] = (240, 20, 10)

        outputs, _, _ = pipe.process_frame(canvas)

        if f == 5:
            # Both confirmed
            assert len(outputs) == 2
            left_trk = min(outputs, key=lambda o: o.box_xyxy[0])
            right_trk = max(outputs, key=lambda o: o.box_xyxy[0])
            assert left_trk.person_id is not None and right_trk.person_id is not None
            assert left_trk.person_id != right_trk.person_id
            person_a_initial_pid = left_trk.person_id
            person_a_initial_tid = left_trk.track_id

        if f == 24:
            assert len(outputs) == 2
            left_trk = min(outputs, key=lambda o: o.box_xyxy[0])
            person_a_reentry_pid = left_trk.person_id
            person_a_reentry_tid = left_trk.track_id

    # Local motion track_id MUST be new after expiry, while global person_id MUST be recovered!
    assert person_a_initial_tid != person_a_reentry_tid
    assert person_a_initial_pid == person_a_reentry_pid
    assert len(gal) == 2
    # Lazy ReID should have triggered ONLY twice: frame 2 (initial confirmation of A & B) and frame 20 (re-entry of A)
    assert ext.calls == 2
    assert ext.crops_extracted == 3


def test_same_frame_conflict_exclusion() -> None:
    """Two simultaneous persons with identical appearance must never receive the same person_id."""
    gal = PersonGallery(GalleryConfig(max_cosine_dist=0.35), device=torch.device("cpu"))
    identical_emb = F.normalize(torch.tensor([[1.0, 0.5, 0.2, 0.1]]), p=2, dim=1)

    # Frame 1: two identical people confirmed together in the same batch
    pids = gal.assign_or_register(torch.cat([identical_emb, identical_emb], dim=0))
    assert pids == [1, 2]

    # Frame 2: person 1 is already active in frame (`excluded_person_ids={1}`), query must match 2
    pids_next = gal.assign_or_register(identical_emb, excluded_person_ids={1})
    assert pids_next == [2]


def test_low_score_occlusion_recovery_without_reid_call() -> None:
    """ByteTrack stage-2 recovers low-confidence occluded detections without breaking track."""
    trk = MotionTracker(TrackerConfig(n_init=2, high_thresh=0.5, low_thresh=0.2))
    box = np.array([[100.0, 100.0, 160.0, 260.0]], dtype=np.float32)
    margin = np.array([50.0], dtype=np.float32)

    # 2 high-score hits -> confirm & request ReID once
    trk.update(DetectionBatch(box, np.array([0.85], dtype=np.float32), margin))
    active, reid_cands = trk.update(DetectionBatch(box + 2, np.array([0.82], dtype=np.float32), margin))
    assert len(active) == 1 and len(reid_cands) == 1
    active[0].person_id = 7
    active[0].needs_reid = False

    # Partial occlusion: score drops to 0.25 (below high_thresh=0.5, above low_thresh=0.2)
    active_occ, reid_occ = trk.update(DetectionBatch(box + 4, np.array([0.25], dtype=np.float32), margin))
    assert len(active_occ) == 1
    assert active_occ[0].person_id == 7
    assert len(reid_occ) == 0


def test_osnet_roi_align_extractor_and_gallery_persistence(tmp_path: Path) -> None:
    """Verify built-in OSNet + torchvision roi_align crop pipeline and .npz gallery save/load."""
    ext = ReidExtractor(
        ReidConfig(arch="osnet_x0_25", pretrained=False),
        device=torch.device("cpu"),
        half=False,
    )
    frame = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    boxes = np.array(
        [[40.0, 50.0, 120.0, 260.0], [200.0, 60.0, 290.0, 280.0], [400.0, 80.0, 480.0, 300.0]],
        dtype=np.float32,
    )
    embs = ext.extract(frame, boxes)
    assert embs.shape == (3, 512)
    norms = torch.linalg.norm(embs, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    npz_file = tmp_path / "gallery.npz"
    g1 = PersonGallery(GalleryConfig(gallery_path=str(npz_file)), device=torch.device("cpu"))
    assigned = g1.assign_or_register(embs)
    assert len(set(assigned)) >= 1
    g1.save()
    assert npz_file.is_file()

    g2 = PersonGallery(GalleryConfig(gallery_path=str(npz_file)), device=torch.device("cpu"))
    assert len(g2) == len(g1)
    assert g2.person_ids == g1.person_ids


def test_end_to_end_three_stage_video_pipeline(tmp_path: Path) -> None:
    """Run full 3-stage threaded pipeline (VideoSource -> FramePipeline -> VideoSink) on an MP4."""
    in_mp4 = tmp_path / "input.mp4"
    out_mp4 = tmp_path / "output.mp4"
    gal_npz = tmp_path / "saved_gallery.npz"

    width, height, fps, num_frames = 320, 240, 20.0, 12
    writer = cv2.VideoWriter(
        str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    script: list[list[tuple[list[float], float]]] = []
    for i in range(num_frames):
        frm = np.full((height, width, 3), 30, dtype=np.uint8)
        x1 = 40 + i * 5
        cv2.rectangle(frm, (x1, 40), (x1 + 50, 180), (200, 120, 40), -1)
        writer.write(frm)
        script.append([([float(x1), 40.0, float(x1 + 50), 180.0], 0.92)])
    writer.release()

    cfg = AppConfig(
        tracker=TrackerConfig(n_init=2, max_age=10),
        reid=ReidConfig(arch="osnet_x0_25", pretrained=False),
        gallery=GalleryConfig(gallery_path=str(gal_npz)),
        pipeline=PipelineConfig(
            source=str(in_mp4),
            device="cpu",
            save_path=str(out_mp4),
            log_interval=0,
        ),
    )
    det = SyntheticDetector(script, width=width, height=height)
    ext = ReidExtractor(cfg.reid, device=torch.device("cpu"), half=False)
    pipe = FramePipeline(cfg, detector=det, extractor=ext)  # type: ignore[arg-type]
    stats = pipe.run()

    assert stats.processed_frames == num_frames
    assert stats.unique_person_ids == 1
    assert stats.reid_triggered_frames == 1  # Triggered ONLY once across 12 frames!
    assert out_mp4.is_file() and gal_npz.is_file()

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == num_frames
    cap.release()

    assert is_live_source("0") is True
    assert is_live_source("rtsp://192.168.1.10:554/live") is True
    assert is_live_source(str(in_mp4)) is False
    pacer = FramePacer(target_fps=100.0, enabled=True)
    assert pacer.pace() == 0.0
