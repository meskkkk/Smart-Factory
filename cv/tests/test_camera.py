from datetime import timezone
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from pipeline.camera import CameraCapture

from pipeline.contracts import (
    CameraProperties,
    FramePacket,
)

from pipeline.exceptions import (
    CameraSourceNotFoundError,
    CameraOpenError,
    CameraNotOpenError,
    CameraReadError,
)


@pytest.fixture
def synthetic_frame():
    """Create a synthetic BGR video frame."""

    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def mock_capture(synthetic_frame):
    """Create a simulated OpenCV VideoCapture object."""

    capture = MagicMock()

    capture.isOpened.return_value = True

    capture.read.return_value = (
        True,
        synthetic_frame,
    )

    properties = {
        cv2.CAP_PROP_FRAME_WIDTH: 640.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
        cv2.CAP_PROP_FPS: 30.0,
        cv2.CAP_PROP_FRAME_COUNT: 254.0,
        cv2.CAP_PROP_POS_MSEC: 40.0,
    }

    capture.get.side_effect = (
        lambda prop: properties.get(prop, 0.0)
    )

    return capture

def test_default_initialization():

    camera = CameraCapture()

    assert camera.source == 0
    assert camera.camera_id == "CAM_01"
    assert camera.is_opened() is False


def test_custom_initialization():

    camera = CameraCapture(
        source=1,
        camera_id="FACTORY_CAM_02",
    )

    assert camera.source == 1
    assert camera.camera_id == "FACTORY_CAM_02"
    assert camera.is_opened() is False

def test_open_camera(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ) as video_capture:

        camera = CameraCapture(source=0)

        camera.open()

        assert camera.is_opened() is True

        video_capture.assert_called_once_with(0)

        camera.release()


def test_open_camera_twice(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ) as video_capture:

        camera = CameraCapture(source=0)

        camera.open()
        camera.open()

        video_capture.assert_called_once_with(0)

        camera.release()


def test_missing_video_file(tmp_path):

    missing_file = tmp_path / "missing.mp4"

    camera = CameraCapture(
        source=str(missing_file),
    )

    with pytest.raises(CameraSourceNotFoundError):
        camera.open()

    assert camera.is_opened() is False


def test_camera_open_failure(mock_capture):

    mock_capture.isOpened.return_value = False

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        camera = CameraCapture(source=99)

        with pytest.raises(CameraOpenError):
            camera.open()

        mock_capture.release.assert_called_once()

        assert camera.is_opened() is False

def test_read_valid_frame(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(source=0) as camera:

            packet = camera.read()

            assert isinstance(packet, FramePacket)
            assert packet.frame_id == 1
            assert packet.resolution == (640, 480)
            assert packet.channels == 3
            assert packet.frame.dtype == np.uint8


def test_frame_id_sequence(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(source=0) as camera:

            packets = [
                camera.read()
                for _ in range(5)
            ]

            frame_ids = [
                packet.frame_id
                for packet in packets
            ]

            assert frame_ids == [1, 2, 3, 4, 5]


def test_frame_metadata(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(
            source=0,
            camera_id="FACTORY_CAM_01",
        ) as camera:

            packet = camera.read()

            assert packet.camera_id == "FACTORY_CAM_01"

            assert packet.captured_at.tzinfo == timezone.utc

            assert packet.source_timestamp_ms is None

            assert packet.read_latency_ms >= 0


def test_live_camera_read_failure(mock_capture):

    mock_capture.read.return_value = (
        False,
        None,
    )

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(source=0) as camera:

            with pytest.raises(CameraReadError):
                camera.read()


def test_empty_frame(mock_capture):

    empty_frame = np.empty(
        (0, 0, 3),
        dtype=np.uint8,
    )

    mock_capture.read.return_value = (
        True,
        empty_frame,
    )

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(source=0) as camera:

            with pytest.raises(CameraReadError):
                camera.read()


def test_video_end_of_stream(
    mock_capture,
    synthetic_frame,
    tmp_path,
):

    video_file = tmp_path / "test.mp4"
    video_file.touch()

    mock_capture.read.side_effect = [
        (True, synthetic_frame),
        (True, synthetic_frame),
        (False, None),
    ]

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(
            source=str(video_file),
        ) as camera:

            assert camera.read().frame_id == 1
            assert camera.read().frame_id == 2

            assert camera.read() is None


def test_video_source_timestamp(
    mock_capture,
    tmp_path,
):

    video_file = tmp_path / "test.mp4"
    video_file.touch()

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(
            source=str(video_file),
        ) as camera:

            packet = camera.read()

            assert packet.source_timestamp_ms == 40.0

def test_live_camera_properties(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(source=0) as camera:

            properties = camera.get_properties()

            assert isinstance(
                properties,
                CameraProperties,
            )

            assert properties.is_live is True
            assert properties.width == 640
            assert properties.height == 480
            assert properties.reported_fps == 30.0
            assert properties.total_frames is None


def test_video_properties(
    mock_capture,
    tmp_path,
):

    video_file = tmp_path / "test.mp4"
    video_file.touch()

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture(
            source=str(video_file),
        ) as camera:

            properties = camera.get_properties()

            assert properties.is_live is False
            assert properties.total_frames == 254
            assert properties.width == 640
            assert properties.height == 480


def test_access_closed_camera():

    camera = CameraCapture()

    with pytest.raises(CameraNotOpenError):
        camera.read()

    with pytest.raises(CameraNotOpenError):
        camera.get_properties()


def test_release_camera(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        camera = CameraCapture()

        camera.open()
        camera.release()

        mock_capture.release.assert_called_once()

        assert camera.is_opened() is False


def test_repeated_release(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        camera = CameraCapture()

        camera.open()

        camera.release()
        camera.release()

        mock_capture.release.assert_called_once()

        assert camera.is_opened() is False


def test_context_manager(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with CameraCapture() as camera:

            assert camera.is_opened() is True

        assert camera.is_opened() is False

        mock_capture.release.assert_called_once()


def test_context_manager_exception_cleanup(
    mock_capture,
):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ):

        with pytest.raises(ValueError):

            with CameraCapture() as camera:

                raise ValueError(
                    "Simulated pipeline failure"
                )

        assert camera.is_opened() is False

        mock_capture.release.assert_called_once()


def test_reopen_resets_frame_id(mock_capture):

    with patch(
        "pipeline.camera.cv2.VideoCapture",
        return_value=mock_capture,
    ) as video_capture:

        camera = CameraCapture()

        camera.open()

        assert camera.read().frame_id == 1
        assert camera.read().frame_id == 2

        camera.release()

        camera.open()

        assert camera.read().frame_id == 1

        camera.release()

        assert video_capture.call_count == 2