"""Unit and end-to-end integration tests for the Person ReID async pipeline."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from person_reid.config import (
    AppConfig,
    GalleryConfig,
    PipelineConfig,
    ReidConfig,
    TrackerConfig,
    resolve_device,
    supports_fp16,
)
from person_reid.detector import DetectionBatch, compute_edge_margins
from person_reid.pipeline.events import PresenceLogger, resolve_camera_id
from person_reid.pipeline.pacer import FramePacer, is_live_source
from person_reid.pipeline.runner import FramePipeline
from person_reid.reid.extractor import ReidExtractor
from person_reid.reid.gallery import PersonGallery
from person_reid.tracker.byte_tracker import MotionTracker
from person_reid.tracker.matching import associate_iou_with_ambiguity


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

    def __init__(self, model_key: str = "color_stub") -> None:
        self.calls = 0
        self.crops_extracted = 0
        self.model_key = model_key
        self.embed_dim = 16
        self.recommended_max_cosine_dist = 0.15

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
    script: list[list[tuple[list[float], float]]] = []
    for f in range(28):
        dets: list[tuple[list[float], float]] = []
        bx = 350 + f * 2
        dets.append(([bx, 100, bx + 60, 260], 0.88))
        if f < 10:
            ax = 50 + f * 4
            dets.append(([ax, 110, ax + 60, 270], 0.91))
        elif f >= 18:
            ax = 80 + (f - 18) * 4
            dets.append(([ax, 120, ax + 60, 280], 0.90))
        script.append(dets)

    cfg = AppConfig(
        tracker=TrackerConfig(
            n_init=3,
            max_age=4,
            high_thresh=0.5,
            low_thresh=0.2,
            reid_refresh_interval=0,
        ),
        gallery=GalleryConfig(max_cosine_dist=0.15, ema_momentum=0.85, persist_gallery=False),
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

    assert person_a_initial_tid != person_a_reentry_tid
    assert person_a_initial_pid == person_a_reentry_pid
    assert len(gal) == 2
    assert ext.calls == 2
    assert ext.crops_extracted == 3


def test_same_frame_conflict_exclusion() -> None:
    """Two simultaneous persons with identical appearance must never receive the same person_id."""
    gal = PersonGallery(
        GalleryConfig(max_cosine_dist=0.35, persist_gallery=False), device=torch.device("cpu")
    )
    identical_emb = F.normalize(torch.tensor([[1.0, 0.5, 0.2, 0.1]]), p=2, dim=1)

    pids = gal.assign_or_register(torch.cat([identical_emb, identical_emb], dim=0))
    assert pids == [1, 2]

    pids_next = gal.assign_or_register(identical_emb, excluded_person_ids={1})
    assert pids_next == [2]


def test_low_score_occlusion_recovery_without_reid_call() -> None:
    """ByteTrack stage-2 recovers low-confidence occluded detections without breaking track."""
    trk = MotionTracker(TrackerConfig(n_init=2, high_thresh=0.5, low_thresh=0.2))
    box = np.array([[100.0, 100.0, 160.0, 260.0]], dtype=np.float32)
    margin = np.array([50.0], dtype=np.float32)

    trk.update(DetectionBatch(box, np.array([0.85], dtype=np.float32), margin))
    active, reid_cands = trk.update(DetectionBatch(box + 2, np.array([0.82], dtype=np.float32), margin))
    assert len(active) == 1 and len(reid_cands) == 1
    active[0].person_id = 7
    active[0].needs_reid = False

    active_occ, reid_occ = trk.update(DetectionBatch(box + 4, np.array([0.25], dtype=np.float32), margin))
    assert len(active_occ) == 1
    assert active_occ[0].person_id == 7
    assert len(reid_occ) == 0


@pytest.mark.parametrize(
    "arch,expected_dim",
    [
        ("dinov2_vits14", 384),
        ("mobileclip2_s0", 512),
        ("eva02_tiny", 192),
        ("tinyvit_5m", 320),
        ("osnet_x0_25", 512),
    ],
)
def test_configurable_distilled_reid_models_and_dynamic_dims(
    tmp_path: Path, arch: str, expected_dim: int
) -> None:
    """Verify distilled foundation presets build cleanly and output expected L2-normalized dims."""
    ext = ReidExtractor(
        ReidConfig(arch=arch, weights_dir=str(tmp_path), pretrained=False),
        device=torch.device("cpu"),
        half=False,
    )
    assert ext.embed_dim == expected_dim
    assert ext.default_gallery_path == tmp_path / "reid" / arch / "gallery.npz"

    frame = np.random.randint(0, 255, size=(360, 480, 3), dtype=np.uint8)
    boxes = np.array([[30.0, 40.0, 110.0, 240.0], [180.0, 50.0, 260.0, 250.0]], dtype=np.float32)
    embs = ext.extract(frame, boxes)
    assert embs.shape == (2, expected_dim)
    norms = torch.linalg.norm(embs, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_split_event_fixes_stop_and_go_inertia_hijack() -> None:
    """When two overlapped people split (A stops, B continues), dual-ReID prevents ID hijack."""
    # Frames 0..4: Person A (Blue) moves right from x=100 to x=140 (speed +10 px/frame) -> gets ID=1
    # Frame 5: Person A STOPS at x=140 (Blue), while hidden Person B (Red) continues right to x=152!
    # Kalman inertia predicts Track 1 near x=150 -> Track 1 physically matches Person B (Red at x=152),
    # while stationary Person A (Blue at x=140) spawns a neighboring split track!
    script: list[list[tuple[list[float], float]]] = []
    for f in range(9):
        if f < 5:
            x = 100 + f * 10
            script.append([([x, 100, x + 60, 260], 0.92)])
        else:
            bx = 152 + (f - 5) * 18  # Moving Person B (Red)
            ax = 140                 # Stationary Person A (Blue)
            script.append([([ax, 100, ax + 60, 260], 0.90), ([bx, 100, bx + 60, 260], 0.91)])

    cfg = AppConfig(
        tracker=TrackerConfig(
            n_init=2,
            split_proximity_ratio=1.5,
            overlap_iou_thresh=0.25,
            overlap_exit_iou=0.05,
            reid_refresh_interval=0,
        ),
        gallery=GalleryConfig(max_cosine_dist=0.15, persist_gallery=False),
        pipeline=PipelineConfig(device="cpu"),
    )
    det = SyntheticDetector(script)
    ext = ColorSignatureExtractor()
    gal = PersonGallery(cfg.gallery, device=torch.device("cpu"))
    pipe = FramePipeline(cfg, detector=det, extractor=ext, gallery=gal)  # type: ignore[arg-type]

    initial_blue_pid: int | None = None
    final_stationary_blue_pid: int | None = None
    final_moving_red_pid: int | None = None

    for f in range(9):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        if f < 5:
            x = 100 + f * 10
            canvas[100:260, x : x + 60] = (240, 20, 10)  # Blue
        else:
            bx = 152 + (f - 5) * 18
            canvas[100:260, 140:200] = (240, 20, 10)     # Stationary Blue (Person A)
            canvas[100:260, bx : bx + 60] = (10, 20, 240)  # Moving Red (Person B)

        outputs, _, _ = pipe.process_frame(canvas)
        if f == 3:
            assert len(outputs) == 1
            initial_blue_pid = outputs[0].person_id
        if f == 8:
            assert len(outputs) == 2
            left_out = min(outputs, key=lambda o: o.box_xyxy[0])
            right_out = max(outputs, key=lambda o: o.box_xyxy[0])
            final_stationary_blue_pid = left_out.person_id
            final_moving_red_pid = right_out.person_id

    assert initial_blue_pid == 1
    assert final_stationary_blue_pid == 1
    assert final_moving_red_pid == 2


def test_crossing_event_and_ambiguity_gating() -> None:
    """Verify ambiguity margin detection and post-crossing separation ReID trigger."""
    # 1. Ambiguity margin test
    trk_boxes = np.array([[100.0, 100.0, 160.0, 260.0]], dtype=np.float32)
    det_boxes = np.array(
        [[102.0, 100.0, 162.0, 260.0], [105.0, 100.0, 165.0, 260.0]], dtype=np.float32
    )
    matches, _, _, ambig = associate_iou_with_ambiguity(
        trk_boxes, det_boxes, iou_thresh=0.3, ambiguity_margin=0.15
    )
    assert len(matches) == 1
    assert 0 in ambig

    # 2. Crossing overlap -> separation ReID verification (realistic continuous motion)
    trk = MotionTracker(
        TrackerConfig(
            n_init=1,
            overlap_iou_thresh=0.25,
            overlap_exit_iou=0.05,
            ambiguity_margin=0.0,
            split_proximity_ratio=0.0,
            reid_refresh_interval=0,
        )
    )
    margin = np.array([40.0, 40.0], dtype=np.float32)
    scores = np.array([0.9, 0.9], dtype=np.float32)

    # Frame 1: two people approaching each other -> initial confirm
    b1 = np.array([[110.0, 100.0, 170.0, 260.0], [180.0, 100.0, 240.0, 260.0]], dtype=np.float32)
    active, cands = trk.update(DetectionBatch(b1, scores, margin))
    assert len(cands) == 2
    for idx, t in enumerate(active, start=1):
        t.person_id = idx
        t.needs_reid = False

    # Frame 2: step inward & overlap heavily (`IoU = 30/90 = 0.33 >= 0.25`) -> `is_overlapped=True`, ReID deferred
    b2 = np.array([[130.0, 100.0, 190.0, 260.0], [160.0, 100.0, 220.0, 260.0]], dtype=np.float32)
    active, cands = trk.update(DetectionBatch(b2, scores, margin))
    assert len(active) == 2 and all(t.is_overlapped for t in active)
    assert len(cands) == 0

    # Frame 3: step past each other (`IoU == 0 <= 0.05`) -> BOTH tracks must trigger post-crossing ReID!
    b3 = np.array([[150.0, 100.0, 210.0, 260.0], [140.0, 100.0, 200.0, 260.0]], dtype=np.float32)
    # One more step so they fully separate (`[175..235]` vs `[110..170]`, IoU == 0)
    trk.update(DetectionBatch(b3, scores, margin))
    b4 = np.array([[175.0, 100.0, 235.0, 260.0], [110.0, 100.0, 170.0, 260.0]], dtype=np.float32)
    active, cands = trk.update(DetectionBatch(b4, scores, margin))
    assert not any(t.is_overlapped for t in active)
    assert len(cands) == 2


def test_periodic_heartbeat_overrides_morphed_identity() -> None:
    """When an uninterrupted track's visual feature drastically changes, heartbeat switches ID."""
    script = [[([100.0 + f * 2, 100.0, 160.0 + f * 2, 260.0], 0.92)] for f in range(7)]
    cfg = AppConfig(
        tracker=TrackerConfig(n_init=2, reid_refresh_interval=4),
        gallery=GalleryConfig(max_cosine_dist=0.15, persist_gallery=False),
        pipeline=PipelineConfig(device="cpu"),
    )
    det = SyntheticDetector(script)
    ext = ColorSignatureExtractor()
    gal = PersonGallery(cfg.gallery, device=torch.device("cpu"))
    pipe = FramePipeline(cfg, detector=det, extractor=ext, gallery=gal)  # type: ignore[arg-type]

    pids_over_time: list[int | None] = []
    for f in range(7):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        x = int(100 + f * 2)
        # Frames 0..3: Pure Blue; Frames 4..6: Morphs into Pure Green!
        color = (240, 10, 10) if f < 4 else (10, 240, 10)
        canvas[100:260, x : x + 60] = color
        outs, _, _ = pipe.process_frame(canvas)
        pids_over_time.append(outs[0].person_id if outs else None)

    # Frame 1 confirms as ID 1; Frame 4 (4th confirmed hit) triggers heartbeat and switches to ID 2!
    assert pids_over_time[1] == 1
    assert pids_over_time[4] == 2
    assert len(gal) == 2


def test_end_to_end_pipeline_and_model_dir_gallery_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify full 3-stage MP4 pipeline + automatic model-directory gallery load/store logs."""
    in_mp4 = tmp_path / "input.mp4"
    out_mp4 = tmp_path / "output.mp4"
    weights_root = tmp_path / "weights_store"

    width, height, fps, num_frames = 320, 240, 20.0, 10
    writer = cv2.VideoWriter(str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    script: list[list[tuple[list[float], float]]] = []
    for i in range(num_frames):
        frm = np.full((height, width, 3), 30, dtype=np.uint8)
        x1 = 40 + i * 4
        cv2.rectangle(frm, (x1, 40), (x1 + 50, 180), (200, 120, 40), -1)
        writer.write(frm)
        script.append([([float(x1), 40.0, float(x1 + 50), 180.0], 0.92)])
    writer.release()

    # Run 1: Empty model directory -> initializes empty, saves to weights_store/reid/eva02_tiny/gallery.npz
    cfg1 = AppConfig(
        tracker=TrackerConfig(n_init=2, max_age=10, reid_refresh_interval=0),
        reid=ReidConfig(arch="eva02_tiny", weights_dir=str(weights_root), pretrained=False),
        gallery=GalleryConfig(persist_gallery=True),
        pipeline=PipelineConfig(source=str(in_mp4), device="cpu", save_path=str(out_mp4), log_interval=0),
    )
    ext1 = ReidExtractor(cfg1.reid, device=torch.device("cpu"), half=False)
    pipe1 = FramePipeline(cfg1, detector=SyntheticDetector(script, width, height), extractor=ext1)  # type: ignore[arg-type]
    stats1 = pipe1.run()
    out1 = capsys.readouterr().out

    expected_gal = weights_root / "reid" / "eva02_tiny" / "gallery.npz"
    assert stats1.processed_frames == num_frames
    assert stats1.unique_person_ids == 1
    assert expected_gal.is_file()
    assert "[Gallery Load] No existing gallery" in out1
    assert "[Gallery Store] Saved 1 person identities (model=eva02_tiny, dim=192)" in out1

    # Run 2: Startup auto-detects and loads existing gallery from model directory!
    pipe2 = FramePipeline(cfg1, detector=SyntheticDetector(script, width, height), extractor=ext1)  # type: ignore[arg-type]
    stats2 = pipe2.run()
    out2 = capsys.readouterr().out
    assert "[Gallery Load] Loaded 1 person identities (model=eva02_tiny, dim=192)" in out2
    assert "[Gallery Store] Saved 1 person identities (model=eva02_tiny, dim=192)" in out2
    assert stats2.unique_person_ids == 1

    assert is_live_source("0") is True
    assert is_live_source("rtsp://192.168.1.10:554/live") is True
    assert is_live_source(str(in_mp4)) is False
    pacer = FramePacer(target_fps=100.0, enabled=True)
    assert pacer.pace() == 0.0


def test_incremental_presence_events_midstream_flush_and_mp4_camera_zero(tmp_path: Path) -> None:
    """Verify incremental JSONL flush before stream end, re-entry splitting, and camera_id=0 for MP4."""
    import json

    assert resolve_camera_id("./demo.mp4") == 0
    assert resolve_camera_id("2") == 2
    assert resolve_camera_id("./demo.mp4", explicit_camera_id="cam_east") == "cam_east"

    events_file = tmp_path / "events.jsonl"
    logger = PresenceLogger(
        events_path=events_file,
        source="./demo.mp4",
        fps=10.0,
        session_gap_sec=0.5,  # >5 frames absence closes interval immediately
    )

    # Person 1 present on frames 1..5 (0.0s .. 0.4s)
    for f in range(1, 6):
        logger.observe_frame(f, {1})

    # Brief 2-frame occlusion (frames 6..7 -> 0.2s <= 0.5s), then back at frame 8 -> stays 1 interval!
    logger.observe_frame(6, set())
    logger.observe_frame(7, set())
    logger.observe_frame(8, {1})
    assert events_file.read_text(encoding="utf-8") == ""

    # Person 1 leaves on frames 9..16 (frame 15 = 1.4s, gap from 0.7s is 0.7s > 0.5s) -> MUST flush mid-stream!
    flushed = 0
    for f in range(9, 17):
        flushed += logger.observe_frame(f, set())
    assert flushed == 1

    # Read file BEFORE close() to prove genuine incremental flushing!
    mid_lines = events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(mid_lines) == 1
    rec1 = json.loads(mid_lines[0])
    assert rec1["person_id"] == 1
    assert rec1["camera_id"] == 0
    assert rec1["start_frame"] == 1 and rec1["end_frame"] == 8
    assert rec1["start_time"] == "00:00:00.000" and rec1["end_time"] == "00:00:00.700"

    # Person 1 re-enters later on frames 20..25 -> flushed as a 2nd entry upon close()
    for f in range(20, 26):
        logger.observe_frame(f, {1})
    logger.close()

    all_lines = events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(all_lines) == 2
    rec2 = json.loads(all_lines[1])
    assert rec2["person_id"] == 1
    assert rec2["camera_id"] == 0
    assert rec2["start_frame"] == 20 and rec2["end_frame"] == 25
    assert rec2["start_time"] == "00:00:01.900" and rec2["end_time"] == "00:00:02.400"


def test_accelerator_resolution_and_four_platform_fp16_support() -> None:
    """Verify FP16 capability detection across CUDA/ROCm, Apple MPS, Intel XPU, and CPU."""
    assert supports_fp16(torch.device("cuda:0")) is True  # Covers NVIDIA CUDA & AMD ROCm (HIP)
    assert supports_fp16(torch.device("mps")) is True     # Apple Silicon Metal
    assert supports_fp16(torch.device("xpu:0")) is True   # Intel Arc / Data Center GPU
    assert supports_fp16(torch.device("cpu")) is False

    # Unavailable accelerators fall back gracefully to CPU
    if not torch.cuda.is_available():
        assert resolve_device("cuda:0").type == "cpu"
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        assert resolve_device("xpu:0").type == "cpu"
