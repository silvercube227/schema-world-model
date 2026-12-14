"""Small shared helpers: device choice, seeding, config loading."""

import os
import random

# Must be set before torch touches MPS: lets unsupported ops fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import yaml


def pick_device() -> torch.device:
    """cuda > mps > cpu, so the same code runs on a Mac, RunPod or Colab."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
