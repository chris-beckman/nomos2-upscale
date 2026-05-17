"""Load spandrel SR and restoration checkpoints with validation."""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from spandrel import ImageModelDescriptor, ModelLoader


def load_sr_model(
    path: Path,
    *,
    device: torch.device,
    strict: bool,
) -> ImageModelDescriptor:
    loader = ModelLoader()
    model = loader.load_from_file(str(path))
    if not isinstance(model, ImageModelDescriptor):
        raise TypeError(f"Expected ImageModelDescriptor, got {type(model)}")
    if model.input_channels != 3 or model.output_channels != 3:
        raise ValueError(
            f"Expected 3-channel RGB model; got in={model.input_channels} out={model.output_channels}"
        )
    purpose = model.purpose
    if purpose != "SR":
        msg = f"Model purpose is {purpose!r}, not 'SR'."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    model = model.to(device=device)
    model.eval()
    return model


def load_restoration_model(
    path: Path,
    *,
    device: torch.device,
    strict: bool,
) -> ImageModelDescriptor:
    """Load a 1× restoration model (e.g. FBCNN) for pre-SR artifact cleanup."""
    loader = ModelLoader()
    model = loader.load_from_file(str(path))
    if not isinstance(model, ImageModelDescriptor):
        raise TypeError(f"Expected ImageModelDescriptor, got {type(model)}")
    if model.input_channels != 3 or model.output_channels != 3:
        raise ValueError(
            f"Expected 3-channel RGB model; got in={model.input_channels} out={model.output_channels}"
        )
    purpose = model.purpose
    if purpose != "Restoration":
        msg = f"Model purpose is {purpose!r}, not 'Restoration'."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    if int(model.scale) != 1:
        msg = f"Restoration model scale is {model.scale}, expected 1."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    model = model.to(device=device)
    model.eval()
    return model


def apply_model_dtype(model: ImageModelDescriptor, dtype: torch.dtype) -> None:
    if dtype == torch.float16:
        model.half()
    elif dtype == torch.bfloat16:
        model.bfloat16()
    else:
        model.float()
