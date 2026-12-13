"""Hardware selection, reproducibility, and runtime measurements."""

from __future__ import annotations

import platform
import random
import resource

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple MPS was requested but is unavailable")
    if name not in {"cpu", "mps", "cuda"}:
        raise ValueError("Device must be auto, cpu, mps, or cuda")
    return torch.device(name)


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple MPS"
    return platform.processor() or "CPU"


def runtime_information(device: torch.device) -> dict:
    maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory_bytes = maximum_rss if platform.system() == "Darwin" else maximum_rss * 1024
    details = {
        "device": str(device),
        "device_name": device_name(device),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "platform": platform.platform(),
        "process_peak_memory_bytes": memory_bytes,
    }
    if device.type == "cuda":
        details["cuda_peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return details

