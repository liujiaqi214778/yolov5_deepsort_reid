"""Three-stage bounded asynchronous video pipeline with monotonic frame pacing."""

from person_reid.pipeline.pacer import FramePacer, is_live_source
from person_reid.pipeline.runner import FramePipeline, PipelineStats
from person_reid.pipeline.sink import VideoSink, draw_tracks
from person_reid.pipeline.source import FramePacket, VideoSource

__all__ = [
    "FramePacer",
    "FramePacket",
    "FramePipeline",
    "PipelineStats",
    "VideoSink",
    "VideoSource",
    "draw_tracks",
    "is_live_source",
]
