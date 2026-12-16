import argparse
from datetime import timezone

from pipeline.camera import CameraCapture


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sentinel Factory AI - Camera Capture Smoke Test"
    )

    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or local video file path",
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=5,
        help="Number of frames to capture",
    )

    parser.add_argument(
        "--camera-id",
        default="CAM_01",
        help="Unique camera identifier",
    )

    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames must be greater than zero")

    return args


def resolve_source(source):
    if source.isdigit():
        return int(source)

    return source


def main():
    args = parse_args()

    source = resolve_source(args.source)

    packets_read = 0
    latencies = []

    with CameraCapture(
        source=source,
        camera_id=args.camera_id,
    ) as camera:

        properties = camera.get_properties()

        print("=" * 50)
        print("CAMERA PROPERTIES")
        print("=" * 50)

        print(f"Camera ID:    {properties.camera_id}")
        print(f"Source:       {properties.source}")
        print(f"Live Source:  {properties.is_live}")
        print(f"Resolution:   {properties.width}x{properties.height}")
        print(f"Reported FPS: {properties.reported_fps}")
        print(f"Total Frames: {properties.total_frames}")

        print("\n" + "=" * 50)
        print("FRAME PACKETS")
        print("=" * 50)

        for expected_id in range(1, args.frames + 1):

            packet = camera.read()

            if packet is None:
                print("\n[INFO] End of video or unreadable frame.")
                break

            packets_read += 1
            latencies.append(packet.read_latency_ms)

            # Validate frame metadata
            assert packet.frame_id == expected_id
            assert packet.camera_id == args.camera_id
            assert packet.captured_at.tzinfo == timezone.utc
            assert packet.read_latency_ms >= 0
            assert packet.width > 0
            assert packet.height > 0
            assert packet.frame.size > 0

            if properties.is_live:
                assert packet.source_timestamp_ms is None

            print(f"\nFrame ID:       {packet.frame_id}")
            print(f"Camera ID:      {packet.camera_id}")
            print(f"Captured At:    {packet.captured_at.isoformat()}")
            print(f"Resolution:     {packet.resolution}")
            print(f"Channels:       {packet.channels}")
            print(f"Source Time:    {packet.source_timestamp_ms}")
            print(f"Read Latency:   {packet.read_latency_ms:.2f} ms")
            print(f"Frame Shape:    {packet.frame.shape}")
            print(f"Data Type:      {packet.frame.dtype}")

    assert not camera.is_opened()
    assert packets_read > 0, "No frames were captured."

    if properties.is_live:
        assert packets_read == args.frames

    print("\n" + "=" * 50)
    print("CAPTURE SUMMARY")
    print("=" * 50)

    print(f"Requested Frames:   {args.frames}")
    print(f"Captured Frames:    {packets_read}")
    print(f"First Frame:        {latencies[0]:.2f} ms")
    print(f"Average Latency:    {sum(latencies) / len(latencies):.2f} ms")
    print(f"Minimum Latency:    {min(latencies):.2f} ms")
    print(f"Maximum Latency:    {max(latencies):.2f} ms")

    if len(latencies) > 1:
        steady_latency = sum(latencies[1:]) / len(latencies[1:])

        print(f"Avg Excl. First:    {steady_latency:.2f} ms")

    print(f"Camera Opened:      {camera.is_opened()}")

    print("\n[PASS] Frame metadata validation.")
    print("[PASS] Camera resources released.")


if __name__ == "__main__":
    main()