"""Stage 1: Asynchronous video/stream capture worker with bounded queue control."""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import threading
import time
import cv2
import numpy as np

from person_reid.pipeline.pacer import is_live_source


@dataclass(slots=True)
class FramePacket:
    """Decoded video frame traveling through the pipeline."""

    frame_idx: int
    timestamp: float
    frame_bgr: np.ndarray


class VideoSource:
    """Threaded frame producer adapting buffering policy to live streams vs local files.

    - Live stream (`is_live=True`): `maxsize=capture_queue_size` (default 2) with
      **drop-oldest** replacement so GPU inference always receives the freshest frame
      with zero accumulated socket/buffer latency.
    - Local file (`is_live=False`): bounded blocking queue (`maxsize=max(4, size)`)
      overlapping video decoding with GPU inference without dropping frames.
    """

    def __init__(
        self,
        source: str,
        vid_stride: int = 1,
        queue_size: int = 2,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.source = str(source)
        self.vid_stride = max(1, int(vid_stride))
        self.is_live = is_live_source(self.source)
        self.stop_event = stop_event or threading.Event()

        cap = self._open_capture()
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(raw_fps) or raw_fps <= 0.1 or raw_fps > 240.0:
            raw_fps = 25.0
        self.source_fps = raw_fps
        self.effective_fps = raw_fps / self.vid_stride
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_live else 0

        self._cap = cap
        eff_qsize = max(1, queue_size) if self.is_live else max(4, queue_size)
        self.queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=eff_qsize)
        self.dropped_frames = 0
        self._thread = threading.Thread(target=self._run, name="CaptureWorker", daemon=True)

    def _open_capture(self) -> cv2.VideoCapture:
        if self.source.isdigit():
            return cv2.VideoCapture(int(self.source))
        if self.is_live:
            return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        return cv2.VideoCapture(self.source)

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float | None = 2.0) -> None:
        self._thread.join(timeout=timeout)

    def get(self, timeout: float = 0.2) -> FramePacket | None | str:
        """Pop next frame packet, `None` on EOF, or `'empty'` on transient timeout."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return "empty"

    def _enqueue_live(self, packet: FramePacket) -> None:
        while not self.stop_event.is_set():
            try:
                self.queue.put_nowait(packet)
                return
            except queue.Full:
                try:
                    evicted = self.queue.get_nowait()
                    if evicted is not None:
                        self.dropped_frames += 1
                except queue.Empty:
                    pass

    def _enqueue_blocking(self, packet: FramePacket | None) -> None:
        while not self.stop_event.is_set():
            try:
                self.queue.put(packet, timeout=0.05)
                return
            except queue.Full:
                continue

    def _run(self) -> None:
        frame_idx = 0
        consecutive_failures = 0
        try:
            while not self.stop_event.is_set():
                # Fast-skip (vid_stride - 1) frames via demux grab without pixel decode
                grab_ok = True
                for _ in range(self.vid_stride - 1):
                    if not self._cap.grab():
                        grab_ok = False
                        break

                ret, frame = self._cap.read() if grab_ok else (False, None)
                if not ret or frame is None:
                    if not self.is_live:
                        break
                    # Live stream transient drop: attempt reconnect with backoff
                    consecutive_failures += 1
                    if consecutive_failures > 15:
                        break
                    self._cap.release()
                    time.sleep(min(0.2 * consecutive_failures, 2.0))
                    self._cap = self._open_capture()
                    continue

                consecutive_failures = 0
                frame_idx += 1
                pkt = FramePacket(
                    frame_idx=frame_idx,
                    timestamp=time.perf_counter(),
                    frame_bgr=frame,
                )
                if self.is_live:
                    self._enqueue_live(pkt)
                else:
                    self._enqueue_blocking(pkt)
        finally:
            self._cap.release()
            # Push EOF sentinel without blocking forever if stopping
            try:
                self.queue.put(None, timeout=0.2)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                    self.queue.put_nowait(None)
                except (queue.Empty, queue.Full):
                    pass
