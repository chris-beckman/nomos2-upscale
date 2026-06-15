from __future__ import annotations

import pytest
import torch

from nomos2_upscaler.device import gpu_backend_label, pick_device


def test_pick_cpu() -> None:
    assert pick_device("cpu").type == "cpu"


def test_pick_cuda_raises_when_unavailable() -> None:
    if torch.cuda.is_available():
        assert pick_device("cuda").type == "cuda"
    else:
        with pytest.raises(RuntimeError, match="CUDA/HIP"):
            pick_device("cuda")


def test_pick_mps_raises_when_unavailable() -> None:
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if mps_ok:
        assert pick_device("mps").type == "mps"
    else:
        with pytest.raises(RuntimeError, match="MPS"):
            pick_device("mps")


def test_auto_prefers_cuda() -> None:
    dev = pick_device("auto")
    if torch.cuda.is_available():
        assert dev.type == "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        assert dev.type == "mps"
    else:
        assert dev.type == "cpu"


def test_backend_label_mps() -> None:
    assert "Apple" in gpu_backend_label(torch.device("mps"))
