"""Monotonic wall-clock frame rate controller (Frame Pacer)."""

from __future__ import annotations

import time

LIVE_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "rtmps://", "http://", "https://", "udp://")


def is_live_source(source: str) -> bool:
    """Return True if `source` is a webcam index or live network stream URL."""
    s = str(source).strip()
    if s.isdigit():
        return True
    return s.lower().startswith(LIVE_PREFIXES)


class FramePacer:
    """Controls output frame cadence for local video preview or stream simulation.

    Rules:
    - Live camera / RTSP input: disabled (`enabled=False`) because the physical camera
      clocks frames naturally and the capture stage drops stale frames instead of sleeping.
    - Local file offline export (`save_path` only): disabled so processing finishes at
      maximum hardware speed while `VideoWriter` header records accurate source FPS.
    - Local file interactive preview (`display=True`) or live push (`rtsp_push_url`):
      enabled so playback matches the original 1.0x video speed instead of fast-forwarding.
    """

    def __init__(self, target_fps: float, enabled: bool) -> None:
        self.target_fps = max(float(target_fps), 1.0)
        self.interval = 1.0 / self.target_fps
        self.enabled = bool(enabled)
        self._start_ts: float | None = None
        self._paced_count = 0

    def pace(self) -> float:
        """Sleep just enough to align the current output frame with the monotonic schedule."""
        if not self.enabled:
            return 0.0

        now = time.perf_counter()
        if self._start_ts is None:
            self._start_ts = now
            self._paced_count = 1
            return 0.0

        target_ts = self._start_ts + self._paced_count * self.interval
        self._paced_count += 1
        remaining = target_ts - now
        if remaining > 0.001:
            time.sleep(remaining)
            return remaining
        # Prevent unbounded catch-up burst after a long pause/stall (>0.5s behind)
        if remaining < -0.5:
            self._start_ts = now - self._paced_count * self.interval
        return 0.0
