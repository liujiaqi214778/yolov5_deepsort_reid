"""Stage 3: Asynchronous rendering, MP4 recording, and FFmpeg live stream sink."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import subprocess as sp
import threading
import cv2
import numpy as np

from person_reid.detector import DetectionBatch
from person_reid.pipeline.pacer import FramePacer
from person_reid.tracker.byte_tracker import TrackOutput

# Distinct BGR palette indexed deterministically by global `person_id`
PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (102, 194, 165),
    (252, 141, 98),
    (141, 160, 203),
    (231, 138, 195),
    (166, 216, 84),
    (255, 217, 47),
)


def _color_for_id(ident: int | None) -> tuple[int, int, int]:
    if ident is None or ident <= 0:
        return (160, 160, 160)
    return PALETTE_BGR[(ident - 1) % len(PALETTE_BGR)]


def draw_tracks(
    frame_bgr: np.ndarray,
    tracks: list[TrackOutput],
    raw_dets: DetectionBatch | None = None,
    hud_text: str | None = None,
) -> np.ndarray:
    """Render person bounding boxes, persistent global Person IDs, and optional HUD."""
    canvas = frame_bgr

    if raw_dets is not None and len(raw_dets) > 0:
        for box in raw_dets.boxes_xyxy:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 110, 110), 1, cv2.LINE_AA)

    for trk in tracks:
        x1, y1, x2, y2 = (
            int(trk.box_xyxy[0]),
            int(trk.box_xyxy[1]),
            int(trk.box_xyxy[2]),
            int(trk.box_xyxy[3]),
        )
        color = _color_for_id(trk.person_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        label = f"ID:{trk.person_id}" if trk.person_id is not None else f"T:{trk.track_id}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top_y = max(y1, th + baseline + 6)
        cv2.rectangle(canvas, (x1, top_y - th - baseline - 6), (x1 + tw + 8, top_y), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, top_y - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

    if hud_text:
        (tw, th), baseline = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (8, 8), (18 + tw, 18 + th + baseline), (24, 24, 24), -1)
        cv2.putText(
            canvas,
            hud_text,
            (13, 13 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    return canvas


@dataclass(slots=True)
class SinkItem:
    """Payload handed off from the GPU inference stage to the async output stage."""

    frame_idx: int
    frame_bgr: np.ndarray
    tracks: list[TrackOutput]
    raw_dets: DetectionBatch | None
    hud_text: str | None


class VideoSink:
    """Background output stage performing box rendering, pacing, MP4 encoding, and FFmpeg push."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        pacer: FramePacer,
        save_path: str | None = None,
        rtsp_push_url: str | None = None,
        enable_display_tap: bool = False,
        queue_size: int = 2,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = max(float(fps), 1.0)
        self.pacer = pacer
        self.stop_event = stop_event or threading.Event()
        self.enable_display_tap = enable_display_tap

        self.queue: queue.Queue[SinkItem | None] = queue.Queue(maxsize=max(2, queue_size))
        self.display_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
        self.error: BaseException | None = None
        self.written_frames = 0

        self._writer: cv2.VideoWriter | None = None
        if save_path:
            out_file = Path(save_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(out_file), fourcc, self.fps, (width, height))
            if not self._writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter at: {save_path}")

        self._ffmpeg_proc: sp.Popen | None = None
        if rtsp_push_url:
            transport_args = (
                ["-f", "flv", rtsp_push_url]
                if rtsp_push_url.lower().startswith("rtmp")
                else ["-f", "rtsp", "-rtsp_transport", "tcp", rtsp_push_url]
            )
            cmd = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-an",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{self.fps:.2f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-g",
                str(max(1, int(round(self.fps)))),
                *transport_args,
            ]
            self._ffmpeg_proc = sp.Popen(cmd, stdin=sp.PIPE, bufsize=width * height * 3 * 2)

        self._thread = threading.Thread(target=self._run, name="SinkWorker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, item: SinkItem | None) -> None:
        while not self.stop_event.is_set():
            try:
                self.queue.put(item, timeout=0.05)
                return
            except queue.Full:
                continue
        if item is None:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass

    def join(self, timeout: float | None = 5.0) -> None:
        self._thread.join(timeout=timeout)

    def _offer_display(self, frame: np.ndarray | None) -> None:
        if not self.enable_display_tap:
            return
        try:
            self.display_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.display_queue.get_nowait()
                self.display_queue.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    item = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if item is None:
                    break

                rendered = draw_tracks(
                    item.frame_bgr,
                    item.tracks,
                    raw_dets=item.raw_dets,
                    hud_text=item.hud_text,
                )

                self.pacer.pace()

                if self._writer is not None:
                    self._writer.write(rendered)

                if self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
                    self._ffmpeg_proc.stdin.write(rendered.tobytes())

                self._offer_display(rendered)
                self.written_frames += 1
        except BaseException as exc:
            self.error = exc
            self.stop_event.set()
        finally:
            self._offer_display(None)
            if self._writer is not None:
                self._writer.release()
            if self._ffmpeg_proc is not None:
                try:
                    if self._ffmpeg_proc.stdin:
                        self._ffmpeg_proc.stdin.close()
                    self._ffmpeg_proc.wait(timeout=2.0)
                except Exception:
                    self._ffmpeg_proc.kill()
