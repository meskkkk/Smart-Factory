from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import numpy as np
import pytest

from pipeline.contracts import CameraProperties, FramePacket


def create_test_packet():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    return FramePacket(
        frame=frame,
        frame_id=1,
        camera_id="CAM_01",
        captured_at=datetime.now(timezone.utc),
        source_timestamp_ms=None,
        read_latency_ms=15.5,
    )


def test_frame_packet_creation():
    packet = create_test_packet()

    assert packet.frame_id == 1
    assert packet.camera_id == "CAM_01"
    assert packet.source_timestamp_ms is None
    assert packet.read_latency_ms == 15.5


def test_frame_dimensions():
    packet = create_test_packet()

    assert packet.width == 640
    assert packet.height == 480
    assert packet.channels == 3


def test_frame_resolution():
    packet = create_test_packet()

    assert packet.resolution == (640, 480)


def test_frame_data_type():
    packet = create_test_packet()

    assert packet.frame.dtype == np.uint8


def test_frame_timestamp_is_utc():
    packet = create_test_packet()

    assert packet.captured_at.tzinfo == timezone.utc


def test_frame_packet_is_frozen():
    packet = create_test_packet()

    with pytest.raises(FrozenInstanceError):
        packet.frame_id = 100


def test_grayscale_frame():
    packet = FramePacket(
        frame=np.zeros((480, 640), dtype=np.uint8),
        frame_id=1,
        camera_id="CAM_01",
        captured_at=datetime.now(timezone.utc),
        source_timestamp_ms=None,
        read_latency_ms=10.0,
    )

    assert packet.channels == 1
    assert packet.resolution == (640, 480)


def test_camera_properties():
    properties = CameraProperties(
        camera_id="CAM_01",
        source=0,
        is_live=True,
        width=640,
        height=480,
        reported_fps=30.0,
        total_frames=None,
    )

    assert properties.camera_id == "CAM_01"
    assert properties.source == 0
    assert properties.is_live is True
    assert properties.reported_fps == 30.0
    assert properties.total_frames is None