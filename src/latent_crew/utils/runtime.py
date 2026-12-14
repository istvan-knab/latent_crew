"""Runtime helpers shared by training and evaluation: seeding, device, mixed precision, W&B."""

import contextlib
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import wandb

from latent_crew.config import SegmentationConfig


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def resolve_device(name: str) -> torch.device:
    """Fails loudly instead of silently training on the CPU."""
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("hardware.device is cuda, but CUDA is not available (CPU-only torch build or no GPU access)")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("hardware.device is mps, but MPS is not available")
    return torch.device(name)


def yolo_device(name: str) -> str:
    """Ultralytics device string ("0" = first CUDA GPU, else "cpu"); fails like `resolve_device` if CUDA is missing."""
    return "0" if resolve_device(name).type == "cuda" else "cpu"


def autocast(device: torch.device, enabled: bool) -> contextlib.AbstractContextManager:
    """bfloat16 mixed precision on CUDA (no GradScaler needed, unlike float16); full precision elsewhere."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def init_wandb(config: SegmentationConfig, run_name: str, extra_tags: List[str] = ()) -> "wandb.Run":
    """Starts a W&B run with the full config; local W&B files go to outputs/wandb (gitignored, mounted in Docker).

    Inside a sweep trial the run already exists (started by `latent_crew.training.sweep` with the full config),
    so that run is returned instead of starting a second one.
    """
    if wandb.run is not None:
        return wandb.run
    log = config.logging
    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    return wandb.init(
        project=log.project,
        entity=log.entity,
        mode=log.mode,
        name=run_name,
        job_type="segmentation",
        tags=list(dict.fromkeys([*log.tags, *extra_tags])),
        config=config.to_dict(),
        dir=out,
    )
