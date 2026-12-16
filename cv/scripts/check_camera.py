import argparse
import time
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sentinel Factory AI - Video Source Diagnostic"
    )

    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or local video file path",
    )

    return parser.parse_args()


def resolve_source(source):
    if source.isdigit():
        return int(source)

    if not Path(source).is_file():
        raise FileNotFoundError(f"Video file not found: {source}")

    return source


def main():
    args = parse_args()

    try:
        source = resolve_source(args.source)
    except FileNotFoundError as error:
        print(f"[ERROR] {error}")
        return 1

    is_camera = isinstance(source, int)

    print(f"[INFO] Source: {source}")
    print(f"[INFO] Source type: {'Camera' if is_camera else 'Video File'}")

    camera = cv2.VideoCapture(source)

    if not camera.isOpened():
        print("[ERROR] Failed to open video source.")
        camera.release()
        return 1

    print("[INFO] Video source opened successfully.")

    reported_fps = camera.get(cv2.CAP_PROP_FPS)

    print(f"[INFO] Reported FPS: {reported_fps:.2f}")
    print("[INFO] Press Q to exit.")

    frame_count = 0
    total_read_time = 0.0
    exit_code = 0

    window_name = "Sentinel Factory AI - Video Diagnostic"

    start_time = time.perf_counter()

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)


        start_time = time.perf_counter()

        while True:
            read_start = time.perf_counter()

            success, frame = camera.read()

            read_end = time.perf_counter()

            if not success or frame is None:
                if is_camera:
                    print("[ERROR] Failed to read camera frame.")
                    exit_code = 1
                else:
                    print("[INFO] End of video or unreadable frame.")

                break

            frame_count += 1

            read_time = read_end - read_start
            total_read_time += read_time

            elapsed_time = time.perf_counter() - start_time

            actual_fps = (
                frame_count / elapsed_time
                if elapsed_time > 0
                else 0.0
            )

            if frame_count == 1:
                height, width = frame.shape[:2]

                print(f"[INFO] Resolution: {width}x{height}")
                print(f"[INFO] Frame shape: {frame.shape}")
                print(f"[INFO] Data type: {frame.dtype}")

            # Create a separate frame for display
            display_width = 960

            height, width = frame.shape[:2]

            display_height = int(height * display_width / width)

            display_frame = cv2.resize(
                frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )

            # FPS overlay
            cv2.putText(
                display_frame,
                f"FPS: {actual_fps:.2f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Frame count overlay
            cv2.putText(
                display_frame,
                f"Frames: {frame_count}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Display the resized frame
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF

            # Exit using Q, q, or ESC
            if key in (ord("q"), ord("Q"), 27):
                print("[INFO] User requested exit.")
                break

            # Exit when the window is closed
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[INFO] Display window closed.")
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")

    finally:
        duration = time.perf_counter() - start_time

        camera.release()

        cv2.destroyAllWindows()

        average_fps = (
            frame_count / duration
            if duration > 0
            else 0.0
        )

        average_read_latency = (
            total_read_time / frame_count * 1000
            if frame_count > 0
            else 0.0
        )

        print("\n" + "=" * 45)
        print("VIDEO SOURCE PERFORMANCE REPORT")
        print("=" * 45)

        print(f"Total frames:       {frame_count}")
        print(f"Duration:           {duration:.2f} seconds")
        print(f"Reported FPS:       {reported_fps:.2f}")
        print(f"Actual FPS:         {average_fps:.2f}")
        print(f"Avg read latency:   {average_read_latency:.2f} ms")

        print("=" * 45)
        print("[INFO] Resources released successfully.")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())