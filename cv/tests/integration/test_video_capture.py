import time
from statistics import mean, median
from datetime import timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline.camera import CameraCapture
from pipeline.contracts import FramePacket


pytestmark = pytest.mark.integration


VIDEO_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "videos"
    / "warehouse_workers_01.mp4"
)


@pytest.fixture
def video_path():

    if not VIDEO_PATH.is_file():
        pytest.skip(
            f"Integration video not found: {VIDEO_PATH}"
        )

    return str(VIDEO_PATH)


def test_real_video_initialization(video_path):

    with CameraCapture(
        source=video_path,
        camera_id="TEST_CAM_01",
    ) as camera:

        assert camera.is_opened()

        properties = camera.get_properties()

        assert properties.camera_id == "TEST_CAM_01"
        assert properties.is_live is False
        assert properties.width == 3840
        assert properties.height == 2160
        assert properties.reported_fps == pytest.approx(25.0)
        assert properties.total_frames == 254

    assert not camera.is_opened()


def test_full_video_capture(video_path):

    frame_count = 0
    previous_source_timestamp = None
    source_timestamps = []

    with CameraCapture(
        source=video_path,
        camera_id="TEST_CAM_01",
    ) as camera:

        properties = camera.get_properties()

        while True:

            packet = camera.read()

            if packet is None:
                break

            frame_count += 1

            # Data contract validation
            assert isinstance(packet, FramePacket)

            # Frame ID continuity
            assert packet.frame_id == frame_count

            # Camera identification
            assert packet.camera_id == "TEST_CAM_01"

            # Frame integrity
            assert packet.frame.size > 0
            assert packet.frame.dtype == np.uint8
            assert packet.channels == 3

            # Resolution validation
            assert packet.width == properties.width
            assert packet.height == properties.height

            # UTC timestamp validation
            assert packet.captured_at.tzinfo == timezone.utc

            # Read latency validation
            assert packet.read_latency_ms >= 0

            # Source timestamp validation
            assert packet.source_timestamp_ms is not None
            assert packet.source_timestamp_ms >= 0

            if previous_source_timestamp is not None:

                assert (
                    packet.source_timestamp_ms
                    > previous_source_timestamp
                )

            previous_source_timestamp = (
                packet.source_timestamp_ms
            )

            source_timestamps.append(
                packet.source_timestamp_ms
            )

        # Full video validation
        assert frame_count == 254
        assert frame_count == properties.total_frames

        # End-of-stream validation
        assert camera.read() is None

    # Resource cleanup
    assert not camera.is_opened()

    # Source timeline validation
    assert source_timestamps[0] == pytest.approx(0.0)

    assert source_timestamps[-1] == pytest.approx(
        10120.0,
        abs=1.0,
    )

    print(f"\nTotal captured frames: {frame_count}")

    print(
        f"First source timestamp: "
        f"{source_timestamps[0]:.2f} ms"
    )

    print(
        f"Last source timestamp: "
        f"{source_timestamps[-1]:.2f} ms"
    )

    print("[PASS] Full video metadata validation.")

def test_reopen_real_video(video_path):

    camera = CameraCapture(
        source=video_path,
        camera_id="TEST_CAM_01",
    )

    with camera:

        first_packet = camera.read()
        second_packet = camera.read()

        assert first_packet is not None
        assert second_packet is not None

        assert first_packet.frame_id == 1
        assert second_packet.frame_id == 2

        first_frame = first_packet.frame.copy()

    assert not camera.is_opened()

    with camera:

        reopened_packet = camera.read()

        assert reopened_packet is not None
        assert reopened_packet.frame_id == 1

        assert reopened_packet.source_timestamp_ms == (
            pytest.approx(0.0)
        )

        assert np.array_equal(
            first_frame,
            reopened_packet.frame,
        )

    assert not camera.is_opened()

@pytest.mark.benchmark
def test_video_capture_performance(video_path):

    latencies = []
    frame_count = 0

    with CameraCapture(
        source=video_path,
    ) as camera:

        start_time = time.perf_counter()

        while True:

            packet = camera.read()

            if packet is None:
                break

            frame_count += 1

            latencies.append(
                packet.read_latency_ms
            )

        elapsed_time = (
            time.perf_counter() - start_time
        )

    assert frame_count == 254
    assert elapsed_time > 0
    assert not camera.is_opened()

    actual_fps = frame_count / elapsed_time

    p95_latency = float(
        np.percentile(latencies, 95)
    )

    print("\n" + "=" * 50)
    print("VIDEO CAPTURE PERFORMANCE")
    print("=" * 50)

    print(f"Total Frames:       {frame_count}")
    print(f"Elapsed Time:       {elapsed_time:.2f} s")
    print(f"Actual FPS:         {actual_fps:.2f}")
    print(f"First Frame:        {latencies[0]:.2f} ms")
    print(f"Mean Latency:       {mean(latencies):.2f} ms")
    print(f"Median Latency:     {median(latencies):.2f} ms")
    print(f"P95 Latency:        {p95_latency:.2f} ms")
    print(f"Minimum Latency:    {min(latencies):.2f} ms")
    print(f"Maximum Latency:    {max(latencies):.2f} ms")

    print(
        f"Mean Excl. First:   "
        f"{mean(latencies[1:]):.2f} ms"
    )