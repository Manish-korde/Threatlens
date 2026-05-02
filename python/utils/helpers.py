"""
Utility helpers
===============
Small standalone functions used across the project.
No business logic here — just plumbing.
"""

import logging
import random
import sys
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds so training runs are reproducible.

    Without this, PyTorch, NumPy, and Python's random module each produce
    different sequences on every run, making it hard to compare experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True   # same conv algorithm every run
        torch.backends.cudnn.benchmark = False       # don't auto-tune (non-deterministic)


def get_device(preference: str = "auto") -> torch.device:
    """
    Pick the best available compute device.

    "auto" priority: CUDA GPU → Apple MPS → CPU
    You can override with "cpu", "cuda", or "mps" explicitly.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(preference)
    logging.getLogger(__name__).info(f"Using device: {device}")
    return device


def setup_logging(level: int = logging.INFO, log_file: Optional[str] = None) -> None:
    """
    Configure the root logger with a timestamped format.

    All loggers in the project (data.loader, training.trainer, api.app, etc.)
    inherit from the root logger, so this one call sets up logging everywhere.

    If log_file is given, output is mirrored to that file as well as stdout.
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    root = logging.getLogger()
    root.setLevel(level)
    # Remove any handlers added by previous calls (e.g. in tests)
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file:
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
