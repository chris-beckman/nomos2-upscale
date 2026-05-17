"""_pick_dtype opinionated defaults and escape hatches."""

from __future__ import annotations

import pytest
import torch

from nomos2_upscaler.pipeline import _pick_dtype


def test_cpu_always_float32_unless_fp16() -> None:
    cpu = torch.device("cpu")
    assert _pick_dtype(cpu, fp16=False, bf16=False, force_fp32=False) == torch.float32
    with pytest.raises(ValueError, match="--bf16 requires"):
        _pick_dtype(cpu, fp16=False, bf16=True, force_fp32=False)
    assert _pick_dtype(cpu, fp16=True, bf16=False, force_fp32=False) == torch.float16


def test_mutex_fp16_bf16() -> None:
    cuda = torch.device("cuda")
    with pytest.raises(ValueError, match="at most one"):
        _pick_dtype(cuda, fp16=True, bf16=True, force_fp32=False)


def test_mutex_fp32_with_low_precision() -> None:
    cuda = torch.device("cuda")
    with pytest.raises(ValueError, match="fp32"):
        _pick_dtype(cuda, fp16=True, bf16=False, force_fp32=True)
    with pytest.raises(ValueError, match="fp32"):
        _pick_dtype(cuda, fp16=False, bf16=True, force_fp32=True)


def test_force_fp32_on_cuda() -> None:
    cuda = torch.device("cuda")
    assert _pick_dtype(cuda, fp16=False, bf16=False, force_fp32=True) == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_default_bf16_when_supported() -> None:
    fn = getattr(torch.cuda, "is_bf16_supported", None)
    if fn is None or not fn():
        assert _pick_dtype(torch.device("cuda"), fp16=False, bf16=False, force_fp32=False) == torch.float32
    else:
        assert _pick_dtype(torch.device("cuda"), fp16=False, bf16=False, force_fp32=False) == torch.bfloat16
