"""Incremental structured presence logger (`person_id - time_interval - camera_id`).

Streams completed presence intervals as append-only JSON Lines (`.jsonl`) in real time:
- While a `person_id` remains visible (or experiences brief occlusion `<= session_gap_sec`),
  their active interval is extended in memory.
- As soon as a `person_id` leaves the camera view for `> session_gap_sec`, the completed
  record is immediately serialized and `flush()`ed to disk (critical for 24/7 live streams).
- If the same `person_id` re-enters the camera minutes later and is re-identified, a new
  presence interval entry is recorded independently.
- On pipeline shutdown / EOF, all remaining open intervals are flushed cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import IO

from person_reid.pipeline.pacer import is_live_source


def resolve_camera_id(source: str, explicit_camera_id: str | int | None = None) -> int | str:
    """Resolve `camera_id` (local video files such as `.mp4` default strictly to `0`)."""
    if explicit_camera_id is not None and str(explicit_camera_id).strip() != "":
        raw = str(explicit_camera_id).strip()
        return int(raw) if raw.lstrip("-").isdigit() else raw

    s = str(source).strip()
    if not is_live_source(s):
        return 0
    if s.isdigit():
        return int(s)
    return s


def format_video_timestamp(seconds: float) -> str:
    """Format elapsed video timeline seconds as `HH:MM:SS.mmm`."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec - hours * 3600 - minutes * 60
    whole_s = int(rem)
    millis = int(round((rem - whole_s) * 1000))
    if millis >= 1000:
        whole_s += 1
        millis -= 1000
    return f"{hours:02d}:{minutes:02d}:{whole_s:02d}.{millis:03d}"


@dataclass(slots=True)
class _ActiveSession:
    person_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    start_time_str: str
    end_time_str: str


class PresenceLogger:
    """Real-time append-only JSONL writer for `person_id - time_range - camera_id` events."""

    def __init__(
        self,
        events_path: str | Path | None,
        source: str,
        fps: float,
        camera_id: str | int | None = None,
        session_gap_sec: float = 1.5,
    ) -> None:
        self.camera_id = resolve_camera_id(source, camera_id)
        self.is_live = is_live_source(source)
        self.fps = max(float(fps), 1.0)
        self.session_gap_sec = max(0.1, float(session_gap_sec))
        self.emitted_records = 0
        self._active: dict[int, _ActiveSession] = {}
        self._fp: IO[str] | None = None
        self.path: Path | None = None

        if events_path:
            self.path = Path(events_path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = open(self.path, mode="a", encoding="utf-8")

    @property
    def enabled(self) -> bool:
        return self._fp is not None

    def _current_time_pair(self, frame_idx: int) -> tuple[float, str]:
        if self.is_live:
            return (
                time.perf_counter(),
                datetime.now().astimezone().isoformat(timespec="milliseconds"),
            )
        # 1-based frame_idx -> 0-based timeline offset `(frame_idx - 1) / fps`
        video_sec = max(0.0, (frame_idx - 1) / self.fps)
        return video_sec, format_video_timestamp(video_sec)

    def observe_frame(self, frame_idx: int, active_person_ids: set[int]) -> int:
        """Update active presence sessions and incrementally flush departed person intervals.

        Returns:
            Number of completed presence entries flushed on this frame.
        """
        if self._fp is None:
            return 0

        now_sec, now_str = self._current_time_pair(frame_idx)

        for pid in active_person_ids:
            sess = self._active.get(pid)
            if sess is None:
                self._active[pid] = _ActiveSession(
                    person_id=pid,
                    start_frame=frame_idx,
                    end_frame=frame_idx,
                    start_sec=now_sec,
                    end_sec=now_sec,
                    start_time_str=now_str,
                    end_time_str=now_str,
                )
            else:
                sess.end_frame = frame_idx
                sess.end_sec = now_sec
                sess.end_time_str = now_str

        # Incrementally flush sessions whose inactivity exceeds `session_gap_sec`
        departed_pids = [
            pid
            for pid, sess in self._active.items()
            if pid not in active_person_ids and (now_sec - sess.end_sec) > self.session_gap_sec
        ]
        if not departed_pids:
            return 0

        departed_sessions = [self._active.pop(pid) for pid in departed_pids]
        departed_sessions.sort(key=lambda s: (s.start_frame, s.person_id))
        for sess in departed_sessions:
            self._write_record(sess)
        self._fp.flush()
        return len(departed_sessions)

    def _write_record(self, sess: _ActiveSession) -> None:
        assert self._fp is not None
        # Add single-frame duration floor (`1 / fps`) so a 1-frame sighting has positive duration
        raw_dur = max(0.0, sess.end_sec - sess.start_sec)
        duration = round(raw_dur if raw_dur > 0.0 else (1.0 / self.fps), 3)
        record = {
            "person_id": sess.person_id,
            "start_time": sess.start_time_str,
            "end_time": sess.end_time_str,
            "duration_sec": duration,
            "camera_id": self.camera_id,
            "start_frame": sess.start_frame,
            "end_frame": sess.end_frame,
        }
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.emitted_records += 1

    def close(self) -> None:
        """Flush all remaining open intervals and close the JSONL file handle."""
        if self._fp is None:
            return
        try:
            if self._active:
                remaining = sorted(
                    self._active.values(), key=lambda s: (s.start_frame, s.person_id)
                )
                self._active.clear()
                for sess in remaining:
                    self._write_record(sess)
            self._fp.flush()
        finally:
            self._fp.close()
            self._fp = None
        if self.path is not None:
            print(
                f"[Events Store] Saved {self.emitted_records} presence records "
                f"(camera_id={self.camera_id}) to '{self.path}'",
                flush=True,
            )
