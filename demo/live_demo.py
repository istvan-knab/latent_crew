"""Demo: the trained models live on a camera stream, with the result drawn over the image.

Modes (switch with the keys while the window is open):
    c  camera only        s  semantic segmentation        d  2D object detection        b  both
    q / Esc  quit

Models: demo/models/segmentation.pt (best.pt from train_segmentation) and demo/models/detection.pt
(best.pt from train_detection), see demo/README.md. A mode whose checkpoint is missing is simply not offered.

Cameras:
    --source webcam     any camera through the OS webcam driver: colour only. An RGB-D segmentation model then
                        gets the dataset's mean depth everywhere (see SegmentationPredictor), so it runs, but
                        effectively as an RGB-only model.
    --source realsense  Intel RealSense (D435i) through its SDK: colour + depth aligned to the colour image;
                        the depth view is shown next to the result.

Run from the repository root:
    demo/live_demo.sh                          # webcam 0, segmentation if its checkpoint exists
    demo/live_demo.sh --camera 1 --mode d      # e.g. the D435i colour stream on a Mac, detection
    demo/live_demo.sh --source realsense       # RGB-D (add --sudo on macOS if the camera is not found)
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from predictors import DetectionPredictor, SegmentationPredictor, pick_device

MODELS_DIR = Path(__file__).resolve().parent / "models"
WINDOW = "Latent Crew live demo (c camera | s segmentation | d detection | b both | q quit)"
MODES = {"c": "camera", "s": "segmentation", "d": "detection", "b": "both"}


# ---- camera sources: read() -> (BGR uint8 [H, W, 3], depth in mm float32 [H, W] or None) -------------------------

class WebcamSource:
    """Colour frames through OpenCV's webcam driver (built-in camera, USB webcam, D435i RGB sensor)."""

    def __init__(self, index: int, width: int, height: int):
        self.index, self.width, self.height = index, width, height
        self.capture = None

    def __enter__(self) -> "WebcamSource":
        self.capture = cv2.VideoCapture(self.index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.capture.isOpened():
            raise SystemExit(f"Camera {self.index} could not be opened: check camera access for the terminal app, "
                             "or find the right index with demo/webcam_stream.sh --list")
        return self

    def __exit__(self, *exc) -> None:
        self.capture.release()

    def read(self) -> tuple[np.ndarray, None]:
        ok, frame = self.capture.read()
        if not ok:
            raise SystemExit(f"Camera {self.index} stopped delivering frames")
        return frame, None


class RealSenseSource:
    """Colour + aligned depth through the RealSense SDK (reuses demo/realsense_stream.py)."""

    def __init__(self, width: int, height: int, fps: int):
        # Imported here: the SDK is an optional extra and only needed for this source
        from realsense_stream import RealSenseStream, StreamSettings
        self.stream = RealSenseStream(StreamSettings(width, height, fps))

    def __enter__(self) -> "RealSenseSource":
        self.stream.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.stream.__exit__(*exc)

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        color, depth_m = self.stream.read()
        return color, depth_m * 1000.0  # the models were trained on depth in millimetres


# ---- drawing helpers -----------------------------------------------------------------------------------------------

def draw_label(image: np.ndarray, text: str, y: int = 25) -> None:
    """Writes `text` at the left edge, white on a black outline so it is readable on any background."""
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness, cv2.LINE_AA)


def colorize_depth(depth_mm: np.ndarray, max_depth_mm: float = 6000.0) -> np.ndarray:
    """Depth -> BGR image (near = warm, far = cold); pixels without a measurement are black."""
    scaled = np.clip(depth_mm / max_depth_mm, 0.0, 1.0)
    color = cv2.applyColorMap(((1.0 - scaled) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[depth_mm == 0] = 0
    return color


class FpsCounter:
    """Frames per second, smoothed with an exponential moving average so the number does not flicker."""

    def __init__(self, smoothing: float = 0.9):
        self.smoothing, self.fps, self.last = smoothing, 0.0, time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        current = 1.0 / max(now - self.last, 1e-6)
        self.last = now
        self.fps = current if self.fps == 0.0 else self.smoothing * self.fps + (1 - self.smoothing) * current
        return self.fps


# ---- demo ----------------------------------------------------------------------------------------------------------

class LiveDemo:
    """Reads frames, runs the models of the current mode and shows the result until q / Esc."""

    def __init__(self, source, segmenter: SegmentationPredictor | None, detector: DetectionPredictor | None,
                 mode: str):
        self.source, self.segmenter, self.detector = source, segmenter, detector
        self.available = {"c"} | ({"s"} if segmenter else set()) | ({"d"} if detector else set())
        if segmenter and detector:
            self.available.add("b")
        self.mode = mode if mode in self.available else "c"
        self.fps = FpsCounter()

    def render(self, frame: np.ndarray, depth_mm: np.ndarray | None) -> np.ndarray:
        """The frame with the current mode's predictions drawn on it (plus the depth view for RGB-D cameras)."""
        out = frame.copy()  # the labels below are drawn in place; keep the camera frame untouched
        if self.mode in ("s", "b"):
            out = self.segmenter.overlay(frame, self.segmenter.predict(frame, depth_mm))
        if self.mode in ("d", "b"):
            out = np.ascontiguousarray(self.detector.overlay(self.detector.predict(frame), out))

        draw_label(out, f"{MODES[self.mode]}  {self.fps.tick():.1f} fps")
        if self.mode in ("s", "b") and self.segmenter.uses_depth and depth_mm is None:
            draw_label(out, "no depth camera: depth = dataset mean (RGB-only)", y=out.shape[0] - 12)
        if depth_mm is not None:
            out = np.hstack([out, colorize_depth(depth_mm)])
        return out

    def run(self) -> None:
        with self.source:
            while True:
                frame, depth_mm = self.source.read()
                cv2.imshow(WINDOW, self.render(frame, depth_mm))
                key = chr(cv2.waitKey(1) & 0xFF)
                if key in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in MODES:
                    if key in self.available:
                        self.mode = key
                    else:
                        print(f"Mode {MODES[key]!r} is not available: its checkpoint is missing (see demo/README.md)")
        cv2.destroyAllWindows()


def load_models(args: argparse.Namespace) -> tuple[SegmentationPredictor | None, DetectionPredictor | None]:
    """Loads every checkpoint that exists; a missing one only disables its mode."""
    device = pick_device(args.device)
    segmenter = detector = None
    if Path(args.seg).is_file():
        segmenter = SegmentationPredictor(args.seg, device)
    else:
        print(f"No segmentation checkpoint at {args.seg}: segmentation mode is off", file=sys.stderr)
    if Path(args.det).is_file():
        detector = DetectionPredictor(args.det, device, args.conf)
    else:
        print(f"No detection checkpoint at {args.det}: detection mode is off", file=sys.stderr)
    return segmenter, detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live segmentation / detection on a camera stream.")
    parser.add_argument("--source", choices=("webcam", "realsense"), default="webcam")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (see demo/webcam_stream.sh --list)")
    parser.add_argument("--mode", choices=tuple(MODES), default="s", help="Start mode (switch with the keys)")
    parser.add_argument("--seg", default=str(MODELS_DIR / "segmentation.pt"), help="Segmentation checkpoint")
    parser.add_argument("--det", default=str(MODELS_DIR / "detection.pt"), help="Detection checkpoint")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30, help="RealSense frame rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    segmenter, detector = load_models(args)
    if args.source == "realsense":
        source = RealSenseSource(args.width, args.height, args.fps)
    else:
        source = WebcamSource(args.camera, args.width, args.height)
    LiveDemo(source, segmenter, detector, args.mode).run()


if __name__ == "__main__":
    main()
