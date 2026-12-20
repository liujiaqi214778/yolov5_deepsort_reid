"""Three-stage asynchronous frame pipeline orchestrating Capture, Lazy-ReID Inference, and Sink."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import sys
import threading
import time
import cv2
import numpy as np

from person_reid.config import AppConfig, resolve_device
from person_reid.detector import DetectionBatch, PersonDetector
from person_reid.pipeline.events import PresenceLogger
from person_reid.pipeline.pacer import FramePacer
from person_reid.pipeline.sink import SinkItem, VideoSink
from person_reid.pipeline.source import VideoSource
from person_reid.reid.extractor import ReidExtractor
from person_reid.reid.gallery import PersonGallery
from person_reid.tracker.byte_tracker import MotionTracker, TrackOutput


@dataclass(slots=True)
class PipelineStats:
    """End-to-end execution telemetry highlighting lazy ReID compute savings."""

    processed_frames: int = 0
    reid_triggered_frames: int = 0
    reid_extracted_boxes: int = 0
    unique_person_ids: int = 0
    emitted_events: int = 0
    dropped_input_frames: int = 0
    elapsed_sec: float = 0.0

    @property
    def avg_fps(self) -> float:
        return self.processed_frames / self.elapsed_sec if self.elapsed_sec > 0 else 0.0

    @property
    def reid_skip_ratio(self) -> float:
        if self.processed_frames == 0:
            return 1.0
        return 1.0 - (self.reid_triggered_frames / self.processed_frames)


class FramePipeline:
    """High-throughput 3-stage pipeline: CaptureWorker -> GPU Inference -> SinkWorker."""

    def __init__(
        self,
        cfg: AppConfig,
        detector: PersonDetector | None = None,
        tracker: MotionTracker | None = None,
        extractor: ReidExtractor | None = None,
        gallery: PersonGallery | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.pipeline.device)

        self.detector = (
            detector
            if detector is not None
            else PersonDetector(cfg.detector, device=self.device, half=cfg.pipeline.half)
        )
        self.tracker = tracker if tracker is not None else MotionTracker(cfg.tracker)
        self.extractor = (
            extractor
            if extractor is not None
            else ReidExtractor(cfg.reid, device=self.device, half=cfg.pipeline.half)
        )
        self.gallery = (
            gallery
            if gallery is not None
            else PersonGallery(
                cfg.gallery,
                device=self.device,
                model_key=getattr(self.extractor, "model_key", cfg.reid.arch),
                embed_dim=getattr(self.extractor, "embed_dim", None),
                default_gallery_path=getattr(self.extractor, "default_gallery_path", None),
                default_max_cosine_dist=getattr(
                    self.extractor, "recommended_max_cosine_dist", 0.32
                ),
            )
        )

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[list[TrackOutput], DetectionBatch, int]:
        """Process a single BGR frame: YOLO -> Two-Stage Motion Track -> Conditional Lazy ReID.

        Returns:
            track_outputs: Immutable snapshots of active confirmed tracks for thread-safe drawing.
            detections: Raw YOLO person detections.
            num_reid_crops: Number of person crops sent through ReID on this frame (0 on most frames).
        """
        detections = self.detector.detect(frame_bgr)
        active_tracks, reid_candidates = self.tracker.update(detections)

        num_reid_crops = len(reid_candidates)
        if num_reid_crops > 0:
            candidate_ids = {t.track_id for t in reid_candidates}
            occupied_pids = {
                t.person_id
                for t in active_tracks
                if t.person_id is not None and t.track_id not in candidate_ids
            }
            query_boxes = np.stack([t.last_det_box for t in reid_candidates], axis=0)
            allow_ema = [not t.is_overlapped for t in reid_candidates]
            embeddings = self.extractor.extract(frame_bgr, query_boxes)
            assigned_pids = self.gallery.assign_or_register(
                embeddings,
                excluded_person_ids=occupied_pids,
                allow_ema_mask=allow_ema,
            )
            for trk, pid in zip(reid_candidates, assigned_pids):
                trk.person_id = pid
                trk.needs_reid = False

        outputs = [
            TrackOutput(
                track_id=t.track_id,
                person_id=t.person_id,
                box_xyxy=t.box_xyxy,
                score=t.last_det_score,
            )
            for t in active_tracks
        ]
        return outputs, detections, num_reid_crops

    def run(self) -> PipelineStats:
        """Execute the full asynchronous video pipeline until EOF or user interrupt."""
        pcfg = self.cfg.pipeline
        stop_event = threading.Event()
        stats = PipelineStats()

        source = VideoSource(
            source=pcfg.source,
            vid_stride=pcfg.vid_stride,
            queue_size=pcfg.capture_queue_size,
            stop_event=stop_event,
        )

        # Auto-determine frame pacing:
        # Never pace live streams; pace local files only when previewing or live-pushing.
        if source.is_live:
            enable_pacing = False
        elif pcfg.pace_playback is not None:
            enable_pacing = pcfg.pace_playback
        else:
            enable_pacing = bool(pcfg.display or pcfg.rtsp_push_url)

        pacer = FramePacer(target_fps=source.effective_fps, enabled=enable_pacing)
        presence_logger = PresenceLogger(
            events_path=pcfg.events_path,
            source=pcfg.source,
            fps=source.effective_fps,
            camera_id=pcfg.camera_id,
            session_gap_sec=pcfg.session_gap_sec,
        )
        sink = VideoSink(
            width=source.width,
            height=source.height,
            fps=source.effective_fps,
            pacer=pacer,
            save_path=pcfg.save_path,
            rtsp_push_url=pcfg.rtsp_push_url,
            enable_display_tap=pcfg.display,
            queue_size=pcfg.sink_queue_size,
            stop_event=stop_event,
        )

        infer_error: list[BaseException] = []
        t_start = time.perf_counter()

        def _inference_loop() -> None:
            window_start = time.perf_counter()
            window_frames = 0
            live_fps = source.effective_fps
            try:
                while not stop_event.is_set():
                    pkt = source.get(timeout=0.1)
                    if pkt == "empty":
                        continue
                    if pkt is None:
                        break

                    tracks_out, dets, n_reid = self.process_frame(pkt.frame_bgr)
                    active_pids = {t.person_id for t in tracks_out if t.person_id is not None}
                    presence_logger.observe_frame(pkt.frame_idx, active_pids)

                    stats.processed_frames += 1
                    window_frames += 1
                    if n_reid > 0:
                        stats.reid_triggered_frames += 1
                        stats.reid_extracted_boxes += n_reid

                    now = time.perf_counter()
                    dt = now - window_start
                    if dt >= 0.5:
                        live_fps = window_frames / dt
                        window_start = now
                        window_frames = 0

                    hud = (
                        f"FPS: {live_fps:5.1f} | Tracks: {len(tracks_out)} | "
                        f"Gallery: {len(self.gallery)} | ReID skip: {stats.reid_skip_ratio * 100:4.1f}%"
                    )
                    sink.submit(
                        SinkItem(
                            frame_idx=pkt.frame_idx,
                            frame_bgr=pkt.frame_bgr,
                            tracks=tracks_out,
                            raw_dets=dets if pcfg.show_det_boxes else None,
                            hud_text=hud,
                        )
                    )

                    if pcfg.log_interval > 0 and stats.processed_frames % pcfg.log_interval == 0:
                        print(
                            f"[Frame {stats.processed_frames:6d}] "
                            f"FPS={live_fps:5.1f} | Active={len(tracks_out):2d} | "
                            f"Gallery={len(self.gallery):3d} | "
                            f"ReID skipped={stats.reid_skip_ratio * 100:4.1f}%",
                            flush=True,
                        )
            except BaseException as exc:
                infer_error.append(exc)
                stop_event.set()
            finally:
                sink.submit(None)

        source.start()
        sink.start()

        try:
            if pcfg.display:
                # Run inference on worker thread so MainThread owns cv2.imshow (macOS/Cocoa safe)
                infer_thread = threading.Thread(target=_inference_loop, name="InferenceWorker", daemon=True)
                infer_thread.start()
                win_name = "Person ReID Pipeline"
                while not stop_event.is_set():
                    try:
                        disp_frame = sink.display_queue.get(timeout=0.05)
                    except queue.Empty:
                        if not infer_thread.is_alive() and not sink._thread.is_alive():
                            break
                        continue
                    if disp_frame is None:
                        break
                    cv2.imshow(win_name, disp_frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        stop_event.set()
                        break
                infer_thread.join(timeout=3.0)
                cv2.destroyAllWindows()
            else:
                _inference_loop()
                sink.join(timeout=10.0)
        except KeyboardInterrupt:
            stop_event.set()
            print("\nInterrupted by user, shutting down pipeline...", file=sys.stderr)
        finally:
            stop_event.set()
            source.join(timeout=2.0)
            sink.join(timeout=3.0)
            presence_logger.close()
            stats.emitted_events = presence_logger.emitted_records
            if self.cfg.gallery.persist_gallery or self.cfg.gallery.gallery_path:
                self.gallery.save(self.cfg.gallery.gallery_path)

        if infer_error:
            raise infer_error[0]
        if sink.error is not None:
            raise sink.error

        stats.elapsed_sec = time.perf_counter() - t_start
        stats.unique_person_ids = len(self.gallery)
        stats.dropped_input_frames = source.dropped_frames
        return stats
