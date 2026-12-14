"""Model wrappers for the live demo: semantic segmentation (smp checkpoint) and 2D detection (Ultralytics YOLO).

Both take one BGR camera frame (uint8 [H, W, 3], as OpenCV delivers it) and return what the demo draws:
    SegmentationPredictor.predict(frame, depth_mm) -> class ids [H, W]
    DetectionPredictor.predict(frame)              -> Ultralytics Results (boxes, class names, confidences)
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from latent_crew.data.segmentation_dataset import DEPTH_STATS_MM, RGB_MEAN, RGB_STD
from latent_crew.models.segmentation import build_segmentation_model
from latent_crew.utils.visualization import class_palette


def pick_device(name: str = "auto") -> torch.device:
    """"auto" = CUDA GPU, else Apple GPU (MPS), else CPU; any other value is used as given."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SegmentationPredictor:
    """Rebuilds the network from a training checkpoint (best.pt) and segments camera frames.

    The preprocessing mirrors SegmentationDataset + EvalTransform: ImageNet-normalised RGB, dataset-normalised
    depth, zero padding (= mean pixel / mean depth) up to a multiple of 32.

    Missing depth: a webcam has no depth, and the RealSense reports 0 where it cannot measure. Such pixels get the
    dataset's mean depth, i.e. 0 after normalisation, which is also what training used for padded areas. An RGB-D
    model therefore still runs on a plain webcam, but it is then effectively RGB-only and less accurate.
    """

    def __init__(self, checkpoint_path: str | Path, device: torch.device):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        dataset = checkpoint["config"]["dataset"]
        self.modalities = dataset["modalities"]
        self.depth_mean, self.depth_std = DEPTH_STATS_MM[dataset["name"]]
        self.class_names = checkpoint["class_names"]
        self.palette = class_palette(len(self.class_names))[:, ::-1]  # RGB -> BGR for OpenCV
        self.device = device

        self.model = build_segmentation_model(checkpoint["model_spec"], pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()
        miou = checkpoint.get("val_metrics", {}).get("mIoU")
        print(f"Segmentation: {checkpoint_path} (epoch {checkpoint['epoch']}"
              f"{f', val mIoU {miou:.3f}' if miou is not None else ''}), {', '.join(self.modalities)} on {device}")

    @property
    def uses_depth(self) -> bool:
        return "depth" in self.modalities

    def _to_tensor(self, frame: np.ndarray, depth_mm: np.ndarray | None) -> torch.Tensor:
        """BGR frame (+ depth in mm) -> normalised [1, C, H, W] tensor, channels in training order."""
        channels = []
        if "rgb" in self.modalities:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            channels.append((rgb - RGB_MEAN) / RGB_STD)
        if self.uses_depth:
            depth = np.zeros(frame.shape[:2], np.float32)  # 0 = dataset mean after normalisation
            if depth_mm is not None:
                valid = depth_mm > 0
                depth[valid] = (depth_mm[valid] - self.depth_mean) / self.depth_std
            channels.append(depth[..., None])
        image = np.concatenate(channels, axis=-1).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(image))[None]

    @torch.inference_mode()
    def predict(self, frame: np.ndarray, depth_mm: np.ndarray | None = None) -> np.ndarray:
        """Class id per pixel, int64 [H, W] (0 .. num_classes - 1)."""
        h, w = frame.shape[:2]
        image = self._to_tensor(frame, depth_mm).to(self.device)
        # The encoder downsamples by 32: pad bottom/right, then cut the prediction back to the frame size
        image = F.pad(image, (0, -w % 32, 0, -h % 32))
        logits = self.model(image)[..., :h, :w]
        return logits.argmax(1)[0].cpu().numpy()

    def overlay(self, frame: np.ndarray, mask: np.ndarray, alpha: float = 0.5, legend: int = 6) -> np.ndarray:
        """Blends the class colours into the frame and lists the `legend` largest classes in the top-right corner."""
        out = cv2.addWeighted(frame, 1 - alpha, self.palette[mask], alpha, 0)
        counts = np.bincount(mask.ravel(), minlength=len(self.class_names))
        for row, k in enumerate(np.argsort(counts)[::-1][:legend]):
            if counts[k] < 0.01 * mask.size:  # skip classes below 1 % of the image
                break
            y = 20 + row * 22
            x = out.shape[1] - 190
            cv2.rectangle(out, (x, y - 12), (x + 14, y + 2), tuple(int(c) for c in self.palette[k]), -1)
            text = f"{self.class_names[k]} {counts[k] / mask.size:.0%}"
            for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(out, text, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
        return out


class DetectionPredictor:
    """Runs a trained Ultralytics YOLO checkpoint (best.pt from train_detection) on camera frames (RGB only)."""

    def __init__(self, checkpoint_path: str | Path, device: torch.device, conf: float = 0.25):
        from ultralytics import YOLO  # imported here: slow import, only needed when detection is used

        self.model = YOLO(str(checkpoint_path))
        # Ultralytics names the first CUDA GPU "0"; "mps" and "cpu" are passed through
        self.device = "0" if device.type == "cuda" else device.type
        self.conf = conf
        print(f"Detection: {checkpoint_path} ({len(self.model.names)} classes) on {device}")

    def predict(self, frame: np.ndarray):
        """Boxes for one BGR frame (Ultralytics Results); the model letterboxes the frame itself."""
        return self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)[0]

    @staticmethod
    def overlay(result, image: np.ndarray) -> np.ndarray:
        """Draws the boxes with class name and confidence onto `image` (e.g. the segmentation overlay)."""
        return result.plot(img=image.copy())
