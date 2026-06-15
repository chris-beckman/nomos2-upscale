"""Device selection and GPU backend labels."""

from __future__ import annotations

from typing import Literal

import torch

DeviceName = Literal["auto", "cpu", "cuda", "mps"]


def pick_device(name: DeviceName) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/HIP requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if name == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def gpu_backend_label(device: torch.device, *, raw_name: str = "") -> str:
    if device.type == "cpu":
        return "CPU"
    if device.type == "mps":
        return "Apple MPS"
    name = raw_name or ""
    hip = getattr(torch.version, "hip", None)
    if hip:
        return f"AMD {name}".strip() if name else "AMD ROCm"
    if "nvidia" in name.lower() or "geforce" in name.lower() or "rtx" in name.lower():
        return f"NVIDIA {name}".strip() if name else "NVIDIA CUDA"
    return f"GPU {name}".strip() if name else "CUDA"


def device_accelerator(device: torch.device) -> bool:
    return device.type in ("cuda", "mps")
