"""Hugging Face preset weights (verified against Hub API)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HfPreset:
    repo_id: str
    filename: str
    revision: str  # pinned Hub commit; bump intentionally when updating weights


PRESETS: dict[str, HfPreset] = {
    "dat": HfPreset(
        "Phips/4xNomos2_hq_dat2",
        "4xNomos2_hq_dat2.safetensors",
        "b64c1bdf9fc707ff6a6a708b29caf3442dc7d7fc",
    ),
    "mosr": HfPreset(
        "Phips/4xNomos2_hq_mosr",
        "4xNomos2_hq_mosr.pth",
        "f547232980f4a67ffb08bbf71d47f5d355c72a23",
    ),
}

# FBCNN: Apache-2.0 — https://github.com/jiaxi-jiang/FBCNN (HF mirror: fofr/comfyui)
RESTORE_PRESETS: dict[str, HfPreset] = {
    "fbcnn": HfPreset(
        "fofr/comfyui",
        "fbcnn/fbcnn_color.pth",
        "0cd0e3e76111f1f2e6f25091581958f381a2357e",
    ),
}

MIN_FFMPEG_MAJOR = 5
