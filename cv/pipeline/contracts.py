from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True, slots=True)
class FramePacket:
    """A captured video frame with its associated metadata."""

    frame: np.ndarray
    frame_id: int
    camera_id: str
    captured_at: datetime
    source_timestamp_ms: float | None
    read_latency_ms: float

    @property
    def width(self) -> int:
        """Return the frame width in pixels."""
        return int(self.frame.shape[1])

    @property
    def height(self) -> int:
        """Return the frame height in pixels."""
        return int(self.frame.shape[0])

    @property
    def channels(self) -> int:
        """Return the number of image channels."""
        if self.frame.ndim == 2:
            return 1

        return int(self.frame.shape[2])

    @property
    def resolution(self) -> tuple[int, int]:
        """Return the frame resolution as (width, height)."""
        return self.width, self.height


@dataclass(frozen=True, slots=True)
class CameraProperties:
    """Properties reported by an opened video source."""

    camera_id: str
    source: int | str
    is_live: bool
    width: int
    height: int
    reported_fps: float
    total_frames: int | None