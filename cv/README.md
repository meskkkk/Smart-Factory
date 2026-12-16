# Sentinel Factory AI — Computer Vision

The Computer Vision (CV) subsystem provides real-time visual safety monitoring for industrial environments. It is designed to detect workplace safety violations, monitor personnel, identify fire and smoke hazards, and generate structured events for backend integration.

## Core Tasks

- PPE detection and compliance checking.
- Fire and smoke detection.
- Person detection and counting.
- Object detection and tracking.
- Video capture and frame processing.
- Multi-model orchestration.
- Structured event generation.
- Backend integration.

## Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | PPE Detection |
| Member 2 | Fire and Smoke Detection |
| Member 3 | CV Pipeline and Integration |

## Technology Stack

| Technology | Purpose | Status |
|---|---|---|
| Python | Core development language | In use |
| OpenCV | Video capture and image processing | In use |
| NumPy | Frame representation and numerical operations | In use |
| Pytest | Automated testing | In use |
| PyTorch | Deep learning inference | Planned |
| Ultralytics YOLOv8 | Object detection | Planned |
| ByteTrack | Multi-object tracking | Planned |
| MQTT | Backend communication | Planned |

## Development Status

The Computer Vision subsystem is currently under development.

| Component | Status |
|---|---|
| Video Capture Module | Implemented and tested |
| Frame Metadata and Data Contracts | Implemented and tested |
| Camera Error Handling | Implemented and tested |
| Person Detection | Planned |
| Frame Preprocessing | Planned |
| Person Counting | Planned |
| Object Tracking | Planned |
| PPE Model Integration | Planned |
| Fire and Smoke Model Integration | Planned |
| Pipeline Orchestration | Planned |
| Event Management | Planned |
| Backend Integration | Planned |

## Project Structure

```text
cv/
├── pipeline/
│   ├── __init__.py
│   ├── camera.py
│   ├── contracts.py
│   └── exceptions.py
├── scripts/
│   ├── check_camera.py
│   └── test_capture.py
├── tests/
│   ├── test_camera.py
│   ├── test_contracts.py
│   └── integration/
│       └── test_video_capture.py
├── data/
│   └── videos/
├── pytest.ini
├── requirements.txt
└── README.md
```

The `data/videos/` directory contains local testing assets and is not tracked by Git.

## Environment Setup

### Prerequisites

- Python 3.12
- Git
- A webcam or local video file for manual testing

### Installation

From the `cv` directory, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify the installed dependencies:

```powershell
python -m pip check
```

## Video Capture Module

The `CameraCapture` class provides a unified interface for accessing local webcams and recorded video files.

### Architecture

```text
      Webcam         Recorded Video
         |                 |
         +--------+--------+
                  |
                  v
           CameraCapture
                  |
                  v
             FramePacket
                  |
                  v
        Downstream CV Pipeline
```

### Features

- Webcam and local video file support.
- Standardized frame metadata through `FramePacket`.
- Configurable camera identifiers.
- Sequential frame identifiers.
- Timezone-aware UTC acquisition timestamps.
- Recorded video source timestamps.
- Frame resolution and channel information.
- Frame read latency measurement.
- Custom camera exceptions.
- Context manager support.
- Automatic resource cleanup on context exit.
- Frame-by-frame processing to reduce memory consumption.

### Basic Usage

#### Live Camera

```python
from pipeline.camera import CameraCapture

with CameraCapture(source=0, camera_id="CAM_01") as camera:
    for _ in range(10):
        packet = camera.read()

        print(packet.frame_id, packet.resolution)
```

#### Recorded Video

```python
from pipeline.camera import CameraCapture

with CameraCapture(
    source="data/videos/warehouse_workers_01.mp4",
    camera_id="CAM_01",
) as camera:

    while True:
        packet = camera.read()

        if packet is None:
            break

        print(packet.frame_id, packet.source_timestamp_ms)
```

## Data Contracts

### FramePacket

Represents a captured video frame and its associated metadata.

| Field / Property | Description |
|---|---|
| `frame` | Captured image as a NumPy array |
| `frame_id` | Sequential frame identifier within a capture session |
| `camera_id` | Source camera identifier |
| `captured_at` | Timezone-aware UTC frame receipt timestamp |
| `source_timestamp_ms` | Relative video timestamp, when available |
| `read_latency_ms` | Frame acquisition latency in milliseconds |
| `width` | Frame width in pixels |
| `height` | Frame height in pixels |
| `channels` | Number of image channels |
| `resolution` | Frame resolution as `(width, height)` |

### CameraProperties

Provides source-level metadata for an opened video source.

| Field | Description |
|---|---|
| `camera_id` | Camera identifier |
| `source` | Camera index or local video path |
| `is_live` | Whether the source is a live camera |
| `width` | Reported frame width |
| `height` | Reported frame height |
| `reported_fps` | Source-reported frame rate |
| `total_frames` | Reported video frame count, when available |

## Error Handling

The camera module uses custom exceptions to distinguish different failure scenarios.

| Exception | Description |
|---|---|
| `CameraError` | Base camera exception |
| `CameraSourceNotFoundError` | Local video source does not exist |
| `CameraOpenError` | Video source cannot be opened |
| `CameraNotOpenError` | Operation attempted on a closed source |
| `CameraReadError` | Live camera frame acquisition failed |

### Error Handling Strategy

The current implementation follows a fail-fast strategy, allowing downstream pipeline components to detect and handle camera failures explicitly.

Normal recorded-video end-of-stream conditions return `None`.

## Diagnostic Tools

### Basic Webcam Diagnostic

```powershell
python scripts/check_camera.py --source 0
```

### Recorded Video Diagnostic

```powershell
python scripts/check_camera.py --source "data/videos/warehouse_workers_01.mp4"
```

### Camera Module Smoke Test

```powershell
python -m scripts.test_capture --source 0 --frames 30
```

### Recorded Video Smoke Test

```powershell
python -m scripts.test_capture --source "data/videos/warehouse_workers_01.mp4" --frames 5
```

### Custom Camera Identifier

```powershell
python -m scripts.test_capture --source 0 --frames 3 --camera-id FACTORY_CAM_01
```

## Testing

The subsystem uses automated unit tests and integration tests to validate functionality, data contracts, error handling, and resource management.

### Unit Tests

Hardware-independent tests using mocked OpenCV capture objects.

```powershell
python -m pytest -m "not integration" -v
```

### Integration Tests

Tests using a real recorded video file.

```powershell
python -m pytest -m integration -v -s
```

### Complete Test Suite

```powershell
python -m pytest -v
```

### Test Results

Validated on December 16, 2026.

| Test Category | Passed | Failed |
|---|---:|---:|
| Data Contract Unit Tests | 8 | 0 |
| Camera Initialization | 2 | 0 |
| Source Management | 4 | 0 |
| Frame Acquisition | 7 | 0 |
| Camera Properties | 3 | 0 |
| Resource Management | 5 | 0 |
| Video Integration Tests | 4 | 0 |
| **Total** | **33** | **0** |

Complete test suite execution time: **9.72 seconds**.

### Integration Test Coverage

- Real video initialization.
- Full video capture.
- Sequential frame identifiers.
- Frame integrity and resolution validation.
- Source timestamp validation.
- UTC timestamp validation.
- End-of-stream handling.
- Video reopening.
- Resource cleanup.
- Capture performance measurement.

Integration tests require the local `warehouse_workers_01.mp4` test video with the expected video properties. Video files are excluded from version control. Tests requiring this file are skipped when it is unavailable.

## Performance Baseline

Benchmark recorded on December 16, 2026.

### Test Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i7-8850H |
| RAM | Approximately 16 GB |
| GPU | NVIDIA Quadro P1000 |
| VRAM | 4 GB |
| Python | 3.12.2 |
| Operating System | Windows |
| AI Inference | Disabled |
| Video Display | Disabled |

### Recorded Video Benchmark

| Metric | Result |
|---|---:|
| Resolution | 3840 × 2160 (4K) |
| Source FPS | 25 FPS |
| Total Frames | 254 |
| Processing Time | 4.81 s |
| Capture Throughput | 52.82 FPS |
| First Frame Latency | 92.91 ms |
| Mean Read Latency | 17.23 ms |
| Median Read Latency | 16.07 ms |
| P95 Read Latency | 21.45 ms |
| Minimum Read Latency | 13.81 ms |
| Maximum Read Latency | 92.91 ms |
| Mean Latency Excluding First Frame | 16.93 ms |

### Live Camera Baseline

| Metric | Result |
|---|---:|
| Resolution | 640 × 480 |
| Reported FPS | 30 FPS |
| Sample Size | 30 Frames |
| First Frame Latency | 1453.89 ms |
| Mean Read Latency | 79.17 ms |
| Mean Latency Excluding First Frame | 31.76 ms |

These measurements represent initial camera capture benchmarks. They do not represent end-to-end AI inference performance or guaranteed real-time processing throughput.

## Known Limitations

- IP camera and RTSP stream support are not implemented.
- Automatic camera reconnection is not implemented.
- Recorded video decoding failures cannot always be distinguished from normal end-of-stream conditions.
- Camera-reported properties depend on the OpenCV backend.
- Acquisition timestamps represent software receipt time, not hardware exposure time.
- Frame metadata is frozen, but the underlying NumPy image remains mutable.
- Frame identifiers reset when a capture session is reopened.
- Long-duration live camera reliability and physical disconnection recovery require further testing.
- Integration tests depend on a specific local video file.
- Performance results are hardware-dependent.

## Development Roadmap

| Phase | Component | Status |
|---|---|---|
| CV-01 | Video Capture Module | Implemented and tested |
| CV-02 | Person Detection | Planned |
| CV-03 | Frame Preprocessing | Planned |
| CV-04 | Person Counting and Tracking | Planned |
| CV-05 | Unified Detector Interface | Planned |
| CV-06 | PPE and Fire/Smoke Model Integration | Planned |
| CV-07 | Multi-Model Orchestration | Planned |
| CV-08 | Temporal Filtering and Safety Rules | Planned |
| CV-09 | Structured Event Management | Planned |
| CV-10 | Backend Integration | Planned |
| CV-11 | System Evaluation and Optimization | Planned |

## Next Development Stage

The next development stage focuses on person detection using a pretrained YOLOv8n model, including environment compatibility validation, detection data contracts, person counting, live camera inference, and performance evaluation.