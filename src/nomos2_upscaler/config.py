"""Hugging Face preset weights (verified against Hub API)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HfPreset:
    repo_id: str
    filename: str


PRESETS: dict[str, HfPreset] = {
    "dat": HfPreset("Phips/4xNomos2_hq_dat2", "4xNomos2_hq_dat2.safetensors"),
    "mosr": HfPreset("Phips/4xNomos2_hq_mosr", "4xNomos2_hq_mosr.pth"),
}

# FBCNN: Apache-2.0 — https://github.com/jiaxi-jiang/FBCNN (HF mirror: fofr/comfyui)
RESTORE_PRESETS: dict[str, HfPreset] = {
    "fbcnn": HfPreset("fofr/comfyui", "fbcnn/fbcnn_color.pth"),
}

MIN_FFMPEG_MAJOR = 5
