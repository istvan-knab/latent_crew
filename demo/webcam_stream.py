"""Demo: live colour image of a camera through the operating system's webcam driver (no RealSense SDK).

Fallback for macOS on Apple Silicon, where the RealSense SDK crashes while opening the D435i IMU
(librealsense issue #14302). Over the normal webcam driver the D435i only delivers its RGB stream, no depth.
Press q (or Esc) to quit.

Run from the repository root:
    demo/webcam_stream.sh --list        # which camera index is which (built-in camera, RealSense, ...)
    demo/webcam_stream.sh --camera 1    # open camera 1

macOS asks once for camera access for the terminal app (System Settings > Privacy & Security > Camera).
"""

import argparse
import time

import cv2
import numpy as np

WINDOW = "Camera: RGB (q to quit)"


def list_cameras(max_index: int = 6) -> None:
    """Tries camera indices 0..max_index-1 and prints the ones that deliver a frame, with their resolution."""
    for index in range(max_index):
        capture = cv2.VideoCapture(index)
        ok, frame = False, None
        for _ in range(30 if capture.isOpened() else 0):  # some cameras need a few frames to warm up
            ok, frame = capture.read()
            if ok:
                break
            time.sleep(0.05)
        capture.release()
        if ok:
            # A D435i shows up as two cameras: the RGB sensor (colour) and the depth module's infrared view (grey)
            grey = frame.ndim == 2 or (np.abs(frame[..., 0].astype(int) - frame[..., 2]).mean() < 1.0)
            print(f"camera {index}: {frame.shape[1]}x{frame.shape[0]}, {'greyscale (infrared?)' if grey else 'colour'}")
        else:
            print(f"camera {index}: no frame")
    print("Open one with: demo/webcam_stream.sh --camera <index>")


def draw_label(image: np.ndarray, text: str) -> None:
    """Writes `text` in the top-left corner, white on a black outline so it is readable on any background."""
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness, cv2.LINE_AA)


def stream(index: int, width: int, height: int) -> None:
    """Shows camera `index` until q or Esc is pressed or the window is closed."""
    capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not capture.isOpened():
        raise SystemExit(f"Camera {index} could not be opened: check camera access for the terminal app, "
                         "or find the right index with --list")
    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise SystemExit(f"Camera {index} stopped delivering frames")
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            draw_label(frame, f"camera {index}  {frame.shape[1]}x{frame.shape[0]}  {fps:.1f} fps")
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Live colour image of a webcam (or a RealSense used as a webcam).")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (see --list)")
    parser.add_argument("--list", action="store_true", help="List the camera indices that deliver frames")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.list:
        list_cameras()
    else:
        stream(args.camera, args.width, args.height)


if __name__ == "__main__":
    main()
