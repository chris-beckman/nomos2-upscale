"""Hugging Face preset weights (verified against Hub API)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HfPreset:
    repo_id: str
    filename: str


# CLI default preset is mosr (VRAM/speed); dat is heavier and much slower on many GPUs.
PRESETS: dict[str, HfPreset] = {
    "dat": HfPreset("Phips/4xNomos2_hq_dat2", "4xNomos2_hq_dat2.safetensors"),
    "mosr": HfPreset("Phips/4xNomos2_hq_mosr", "4xNomos2_hq_mosr.pth"),
}

# FBCNN color JPEG artifact removal (Apache-2.0); hosted mirror for hf_hub_download.
RESTORE_PRESETS: dict[str, HfPreset] = {
    "fbcnn": HfPreset("fofr/comfyui", "fbcnn/fbcnn_color.pth"),
}

MIN_FFMPEG_MAJOR = 5
