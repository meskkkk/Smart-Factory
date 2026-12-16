import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .contracts import CameraProperties, FramePacket

from .contracts import CameraProperties, FramePacket

from .exceptions import (
    CameraSourceNotFoundError,
    CameraOpenError,
    CameraNotOpenError,
    CameraReadError,
)



class CameraCapture:
    """Manage video capture and frame metadata."""

    def __init__(
        self,
        source: int | str = 0,
        camera_id: str = "CAM_01",
    ) -> None:

        self.source = source
        self.camera_id = camera_id

        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

        self._is_live = isinstance(source, int)

    def open(self) -> None:
        """Open the configured video source."""

        if self.is_opened():
            return

        if not self._is_live:
            if not Path(self.source).is_file():
                raise CameraSourceNotFoundError(
                    f"Video file not found: {self.source}"
                )

        capture = cv2.VideoCapture(self.source)

        if not capture.isOpened():
            capture.release()

            raise CameraOpenError(
                f"Failed to open video source: {self.source}"
            )

        self._capture = capture
        self._frame_id = 0

    def is_opened(self) -> bool:
        """Check whether the video source is open."""

        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    def read(self) -> FramePacket | None:
        """Read a frame and attach its metadata."""

        if not self.is_opened():
            raise CameraNotOpenError(
              f"Video source is not open: {self.camera_id}"
            )

        read_start = time.perf_counter()

        success, frame = self._capture.read()

        read_end = time.perf_counter()

        if not success or frame is None or frame.size == 0:

            if self._is_live:
                raise CameraReadError(
                    f"Failed to read frame from {self.camera_id}"
                )

            return None

        captured_at = datetime.now(timezone.utc)

        self._frame_id += 1

        read_latency_ms = (
            read_end - read_start
        ) * 1000

        source_timestamp_ms = None

        if not self._is_live:
            timestamp = self._capture.get(
                cv2.CAP_PROP_POS_MSEC
            )

            if math.isfinite(timestamp) and timestamp >= 0:
                source_timestamp_ms = float(timestamp)

        return FramePacket(
            frame=frame,
            frame_id=self._frame_id,
            camera_id=self.camera_id,
            captured_at=captured_at,
            source_timestamp_ms=source_timestamp_ms,
            read_latency_ms=read_latency_ms,
        )

    def get_properties(self) -> CameraProperties:
        """Return properties reported by the video source."""

        if not self.is_opened():
           raise CameraNotOpenError(
             f"Video source is not open: {self.camera_id}"
        )

        total_frames = None

        if not self._is_live:
            frame_count = self._capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

            if math.isfinite(frame_count) and frame_count > 0:
                total_frames = int(frame_count)

        return CameraProperties(
            camera_id=self.camera_id,
            source=self.source,
            is_live=self._is_live,
            width=int(
                self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            ),
            height=int(
                self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            ),
            reported_fps=float(
                self._capture.get(cv2.CAP_PROP_FPS)
            ),
            total_frames=total_frames,
        )

    def release(self) -> None:
        """Release video capture resources."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "CameraCapture":
        """Open the source when entering a context."""

        self.open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        """Release resources when leaving a context."""

        self.release()