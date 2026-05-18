"""End-to-end decode → SR → encode → mux."""

from __future__ import annotations

import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn

from nomos2_upscaler.delivery_profiles import build_ffmpeg_video_encoder_args, resolve_video_settings
from nomos2_upscaler.detail_enhance import apply_detail_enhance
from nomos2_upscaler.temporal_fuse import TemporalMode, apply_temporal_fuse, resolve_temporal_mode
from nomos2_upscaler.ffmpeg_exec import (
    check_ffmpeg_version,
    probe_libx265_available,
    probe_zscale_available,
    tail_stderr,
    write_log,
)
from nomos2_upscaler.ffprobe import VideoProbe, fps_as_filter_fraction, probe_video
from nomos2_upscaler.model_loader import apply_model_dtype, load_restoration_model, load_sr_model
from nomos2_upscaler.progress_eta import FramePaceColumn, RollingEtaColumn
from nomos2_upscaler.tiling import ResizeMode, downscale_max_height, resize_to_hw, upscale_with_oom_retry

Quality = Literal["balanced", "fast", "archive"]
Resolution = Literal["1080", "1440", "4k"]
RestoreMode = Literal["fbcnn", "off"]

CAP_HEIGHT = {"1080": 1080, "1440": 1440, "4k": 2160}

# Opinionated defaults: fewer tile forwards on large frames when VRAM allows; OOM path still halves.
DEFAULT_LR_TILE_SIZE = 896

SCENE_CUT_DEFAULT = 0.12
# Slightly higher blend softens motion edges without disabling temporal stability.
TEMPORAL_BLEND_DEFAULT = 0.14
RESIZE_MODE_DEFAULT: ResizeMode = "area"

# Edge recovery on LR frames after FBCNN (before 4× SR); post-SR detail is off by default.
RESTORE_DETAIL_SCALE = 0.55


CleanupLevel = Literal["off", "light", "full"]


def _resolve_cleanup_levels(
    *,
    restore_on: bool,
    deband: bool,
    deblock: bool,
    clean_source: bool,
) -> tuple[CleanupLevel, CleanupLevel]:
    """Return (deband_level, deblock_level) for decode vf."""
    if clean_source:
        return "full", "full"
    deband_lvl: CleanupLevel = "full" if deband else "off"
    deblock_lvl: CleanupLevel = "full" if deblock else "off"
    if restore_on and deband_lvl == "off" and deblock_lvl == "off":
        return "light", "light"
    return deband_lvl, deblock_lvl


def _source_cleanup_vf(*, deband: CleanupLevel, deblock: CleanupLevel) -> str:
    """Decode filters for compressed sources (before rgb24)."""
    parts: list[str] = []
    if deblock != "off":
        block = 5 if deblock == "light" else 6
        parts.append(f"deblock=filter=weak:block={block}")
    if deband != "off":
        if deband == "light":
            parts.append("gradfun=strength=0.90:radius=12")
        else:
            parts.append("gradfun=strength=1.0:radius=14")
    if not parts:
        return ""
    return "," + ",".join(parts)


def _build_decode_vf(
    fps_str: str,
    *,
    use_zscale: bool,
    deband: CleanupLevel,
    deblock: CleanupLevel,
) -> str:
    fps_seg = f",fps={fps_str}"
    cleanup_seg = _source_cleanup_vf(deband=deband, deblock=deblock)
    # yuv420p step lets deblock/gradfun run on luma before SR (source artifact cleanup).
    if use_zscale:
        return (
            "zscale=matrixin=bt709:primariesin=bt709:transferin=bt709:rangein=tv:"
            "matrix=bt709:primaries=bt709:transfer=bt709:range=pc,format=yuv420p"
            + cleanup_seg
            + ",format=rgb24"
            + fps_seg
        )
    mid = f"scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=yuv420p{cleanup_seg},format=rgb24"
    return f"{mid}{fps_seg}"


def _encode_pixel_format(codec: str, *, ten_bit: bool) -> str:
    if codec == "libx265" and ten_bit:
        return "yuv420p10le"
    return "yuv420p"


def _parse_fps_arg(s: str) -> tuple[int, int]:
    s = s.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return (int(a), int(b))
    x = float(s)
    return (int(round(x * 1001)), 1001) if abs(x - 30000 / 1001) < 1e-3 else (int(round(x * 1000)), 1000)


def compute_output_size(sw: int, sh: int, cap_h: int, scale: int) -> tuple[int, int]:
    w4, h4 = sw * scale, sh * scale
    if h4 <= cap_h:
        return w4, h4
    new_h = cap_h
    new_w = max(1, int(round(w4 * (new_h / h4))))
    return new_w, new_h


def _audio_mux_args(audio_codec: str | None, channels: int) -> list[str]:
    if audio_codec in ("aac", "ac3", "eac3", "opus"):
        return ["-c:a", "copy"]
    br = "384k" if channels > 2 else "192k"
    return ["-c:a", "aac", "-b:a", br]


def _mux_command(
    ffmpeg: str,
    partial_video: Path,
    source: Path,
    output: Path,
    probe: VideoProbe,
) -> list[str]:
    base = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(partial_video),
        "-i",
        str(source),
        "-map",
        "0:v:0",
    ]
    if probe.audio_codec:
        base += [
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            *_audio_mux_args(probe.audio_codec, probe.audio_channels),
        ]
    else:
        base += ["-c:v", "copy", "-an"]
    base += ["-movflags", "+faststart", str(output)]
    return base


def _pick_device(name: Literal["auto", "cpu", "cuda"]) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/HIP requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pick_dtype(
    device: torch.device,
    *,
    fp16: bool,
    bf16: bool,
    force_fp32: bool,
) -> torch.dtype:
    if fp16 and bf16:
        raise ValueError("Specify at most one of --fp16 and --bf16")
    if force_fp32 and fp16:
        raise ValueError("Cannot combine --fp32 with --fp16")
    if force_fp32 and bf16:
        raise ValueError("Cannot combine --fp32 with --bf16")
    if fp16:
        return torch.float16
    if bf16:
        if device.type == "cpu":
            raise ValueError("--bf16 requires GPU")
        return torch.bfloat16
    if force_fp32:
        return torch.float32
    if device.type == "cuda":
        supported = getattr(torch.cuda, "is_bf16_supported", None)
        if supported is not None and supported():
            return torch.bfloat16
    return torch.float32


class UpscaleConfig:
    __slots__ = (
        "input_path",
        "output_path",
        "resolution",
        "quality",
        "device",
        "compat_h264",
        "dry_run",
        "model_path",
        "preset",
        "strict",
        "output_fps",
        "tile_size",
        "tile_pad",
        "queue_size",
        "keep_logs",
        "video_codec",
        "crf",
        "encoder_preset",
        "fp16",
        "bf16",
        "force_fp32",
        "ffmpeg",
        "ffprobe",
        "legacy_709_decode",
        "deband",
        "deblock",
        "clean_source",
        "eight_bit_encode",
        "no_temporal_blend",
        "temporal",
        "temporal_blend",
        "scene_cut_threshold",
        "benchmark_frames",
        "detail_enhance",
        "x265_params",
        "restore",
        "restore_model_path",
    )

    def __init__(
        self,
        *,
        input_path: Path,
        output_path: Path,
        resolution: Resolution,
        quality: Quality = "balanced",
        device: Literal["auto", "cpu", "cuda"] = "auto",
        compat_h264: bool = False,
        dry_run: bool = False,
        model_path: Path | None = None,
        preset: Literal["dat", "mosr"] = "mosr",
        strict: bool = False,
        output_fps: str | None = None,
        tile_size: int = DEFAULT_LR_TILE_SIZE,
        tile_pad: int = 48,
        queue_size: int = 6,
        keep_logs: bool = False,
        video_codec: str | None = None,
        crf: int | None = None,
        encoder_preset: str | None = None,
        fp16: bool = False,
        bf16: bool = False,
        force_fp32: bool = False,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        legacy_709_decode: bool = False,
        deband: bool = False,
        deblock: bool = False,
        clean_source: bool = False,
        eight_bit_encode: bool = False,
        no_temporal_blend: bool = False,
        temporal: TemporalMode = "unified",
        temporal_blend: float = TEMPORAL_BLEND_DEFAULT,
        scene_cut_threshold: float = SCENE_CUT_DEFAULT,
        benchmark_frames: int | None = None,
        detail_enhance: bool = False,
        x265_params: str | None = None,
        restore: RestoreMode = "fbcnn",
        restore_model_path: Path | None = None,
    ) -> None:
        self.input_path = input_path
        self.output_path = output_path
        self.resolution = resolution
        self.quality = quality
        self.device = device
        self.compat_h264 = compat_h264
        self.dry_run = dry_run
        self.model_path = model_path
        self.preset = preset
        self.strict = strict
        self.output_fps = output_fps
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        self.queue_size = queue_size
        self.keep_logs = keep_logs
        self.video_codec = video_codec
        self.crf = crf
        self.encoder_preset = encoder_preset
        self.fp16 = fp16
        self.bf16 = bf16
        self.force_fp32 = force_fp32
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.legacy_709_decode = legacy_709_decode
        self.deband = deband or clean_source
        self.deblock = deblock or clean_source
        self.clean_source = clean_source
        self.eight_bit_encode = eight_bit_encode
        self.no_temporal_blend = no_temporal_blend
        self.temporal = temporal
        self.temporal_blend = temporal_blend
        self.scene_cut_threshold = scene_cut_threshold
        self.benchmark_frames = benchmark_frames
        self.detail_enhance = detail_enhance
        self.x265_params = x265_params
        self.restore = restore
        self.restore_model_path = restore_model_path


def run_upscale(
    cfg: UpscaleConfig,
    *,
    model_file: Path,
    restore_model_file: Path | None,
    console,
) -> None:
    check_ffmpeg_version(cfg.ffmpeg)
    libx265_ok = probe_libx265_available(cfg.ffmpeg)
    if not libx265_ok and not cfg.compat_h264:
        console.print("[yellow]libx265 not found; falling back to libx264 for this run.[/yellow]")

    probe = probe_video(cfg.input_path, cfg.ffprobe)
    fps_num, fps_den = probe.fps_num, probe.fps_den
    if cfg.output_fps:
        fps_num, fps_den = _parse_fps_arg(cfg.output_fps)

    tmode = resolve_temporal_mode(temporal=cfg.temporal, no_temporal_blend=cfg.no_temporal_blend)

    fps_str = fps_as_filter_fraction(fps_num, fps_den)
    cap_h = CAP_HEIGHT[cfg.resolution]
    out_w, out_h = compute_output_size(probe.width, probe.height, cap_h, scale=4)

    vset = resolve_video_settings(
        quality=cfg.quality,
        final_height=out_h,
        libx265_available=libx265_ok,
        compat_h264=cfg.compat_h264,
        video_codec=cfg.video_codec,
        crf=cfg.crf,
        encoder_preset=cfg.encoder_preset,
        x265_params=cfg.x265_params,
    )
    gop_args = build_ffmpeg_video_encoder_args(vset, fps_num, fps_den)

    use_zscale = (not cfg.legacy_709_decode) and probe_zscale_available(cfg.ffmpeg)
    deband_lvl, deblock_lvl = _resolve_cleanup_levels(
        restore_on=cfg.restore != "off",
        deband=cfg.deband,
        deblock=cfg.deblock,
        clean_source=cfg.clean_source,
    )
    decode_vf = _build_decode_vf(
        fps_str,
        use_zscale=use_zscale,
        deband=deband_lvl,
        deblock=deblock_lvl,
    )
    ten_bit = vset.codec == "libx265" and not cfg.eight_bit_encode
    enc_pix = _encode_pixel_format(vset.codec, ten_bit=ten_bit)

    decode_argv = [
        cfg.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(cfg.input_path),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        decode_vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{probe.width}x{probe.height}",
        "pipe:1",
    ]

    enc_argv = [
        cfg.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{out_w}x{out_h}",
        "-framerate",
        fps_str,
        "-i",
        "-",
        "-an",
        "-sn",
        "-c:v",
        vset.codec,
        *gop_args,
        "-pix_fmt",
        enc_pix,
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "__OUT__",
    ]

    log_path = Path(
        tempfile.mkstemp(suffix=".ffmpeg.log", prefix="nomos2_")[1]
        if not cfg.keep_logs
        else str(cfg.output_path) + ".ffmpeg.log"
    )

    if cfg.dry_run:
        enc_argv_dry = [x if x != "__OUT__" else str(cfg.output_path) for x in enc_argv]
        console.print("[bold]Dry run[/bold] — resolved commands:\n")
        console.print(" ".join(decode_argv))
        console.print()
        console.print(" ".join(enc_argv_dry))
        console.print()
        console.print(f"SR model: {model_file}")
        if restore_model_file is not None:
            console.print(f"Pre-restore (default): {restore_model_file}")
        else:
            console.print("Pre-restore: off")
        console.print(f"Output: {cfg.output_path} (raw {out_w}x{out_h}, {vset.codec} CRF {vset.crf}, {enc_pix})")
        xp_note = vset.x265_params if vset.codec == "libx265" else None
        cleanup_note = ""
        if deband_lvl != "off" or deblock_lvl != "off":
            cleanup_note = f" cleanup(deband={deband_lvl},deblock={deblock_lvl})"
        console.print(
            f"Decode: {'zscale' if use_zscale else 'scale'} 709 TV→PC{cleanup_note} | "
            f"Temporal: {tmode} (blend {cfg.temporal_blend:g}, scene gate {cfg.scene_cut_threshold:g}) | "
            f"Detail: {'on' if cfg.detail_enhance else 'off'}"
        )
        if xp_note:
            console.print(f"libx265 -x265-params: {xp_note}")
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="nomos2_"))
    partial_video = tmp_dir / "video_only.mp4"
    try:
        device = _pick_device(cfg.device)
        dtype = _pick_dtype(device, fp16=cfg.fp16, bf16=cfg.bf16, force_fp32=cfg.force_fp32)
        if device.type != "cuda":
            console.print(
                "[bold red]WARNING:[/bold red] Running on CPU — expect ~10–50× slower than GPU. "
                "Use ROCm/CUDA PyTorch and pass [bold]--device cuda[/bold] (Docker: "
                "./scripts/docker-upscale.sh with /dev/kfd and /dev/dri)."
            )
        else:
            name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else "cuda"
            console.print(f"Inference: {device} ({dtype}) | SR preset: {cfg.preset} | restore: {cfg.restore}")
            if cfg.restore != "off":
                console.print(
                    "[dim]FBCNN + SR both resident on GPU — tight VRAM may force small tiles. "
                    "Try --preset mosr, --restore off, or a lower --resolution cap if pace is very slow.[/dim]"
                )
        model = load_sr_model(
            model_file,
            device=device,
            strict=cfg.strict,
        )
        apply_model_dtype(model, dtype)
        restore_model = None
        if restore_model_file is not None:
            restore_model = load_restoration_model(
                restore_model_file,
                device=device,
                strict=cfg.strict,
            )
            apply_model_dtype(restore_model, dtype)
        scale = int(model.scale)

        out_w, out_h = compute_output_size(probe.width, probe.height, cap_h, scale=scale)
        vset = resolve_video_settings(
            quality=cfg.quality,
            final_height=out_h,
            libx265_available=libx265_ok,
            compat_h264=cfg.compat_h264,
            video_codec=cfg.video_codec,
            crf=cfg.crf,
            encoder_preset=cfg.encoder_preset,
            x265_params=cfg.x265_params,
        )
        gop_args = build_ffmpeg_video_encoder_args(vset, fps_num, fps_den)
        ten_bit = vset.codec == "libx265" and not cfg.eight_bit_encode
        enc_pix = _encode_pixel_format(vset.codec, ten_bit=ten_bit)
        enc_argv_run = [
            cfg.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{out_w}x{out_h}",
            "-framerate",
            fps_str,
            "-i",
            "-",
            "-an",
            "-sn",
            "-c:v",
            vset.codec,
            *gop_args,
            "-pix_fmt",
            enc_pix,
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            str(partial_video),
        ]

        def sr_forward(x: torch.Tensor) -> torch.Tensor:
            return model(x.to(dtype=dtype))

        def restore_forward(x: torch.Tensor) -> torch.Tensor:
            assert restore_model is not None
            return restore_model(x.to(dtype=dtype))

        frame_bytes = probe.width * probe.height * 3
        est_frames = max(1, int(probe.duration_sec * fps_num / max(1, fps_den)))

        enc_proc = subprocess.Popen(
            enc_argv_run,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        dec_proc = subprocess.Popen(
            decode_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert enc_proc.stdin is not None and dec_proc.stdout is not None

        dec_stderr: list[str] = []
        enc_stderr: list[str] = []

        def _drain_dec() -> None:
            assert dec_proc.stderr is not None
            while True:
                raw = dec_proc.stderr.readline()
                if not raw:
                    break
                dec_stderr.append(raw.decode("utf-8", errors="replace").rstrip())

        def _drain_enc() -> None:
            assert enc_proc.stderr is not None
            while True:
                raw = enc_proc.stderr.readline()
                if not raw:
                    break
                enc_stderr.append(raw.decode("utf-8", errors="replace").rstrip())

        threading.Thread(target=_drain_dec, daemon=True).start()
        threading.Thread(target=_drain_enc, daemon=True).start()

        q: queue.Queue[bytes | None] = queue.Queue(maxsize=cfg.queue_size)
        buf = bytearray()

        def reader() -> None:
            assert dec_proc.stdout is not None
            try:
                while True:
                    chunk = dec_proc.stdout.read(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= frame_bytes:
                        q.put(bytes(buf[:frame_bytes]))
                        del buf[:frame_bytes]
            finally:
                q.put(None)
                dec_proc.stdout.close()

        tr = threading.Thread(target=reader, daemon=True)
        tr.start()

        prev_hr: torch.Tensor | None = None
        prev_lr: torch.Tensor | None = None
        frame_wall_s: deque[float] = deque(maxlen=24)

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            MofNCompleteColumn(),
            RollingEtaColumn(frame_wall_s),
            FramePaceColumn(frame_wall_s),
            console=console,
        ) as progress:
            task = progress.add_task("Upscaling", total=est_frames)
            count = 0
            while True:
                item = q.get()
                if item is None:
                    break
                t0 = time.perf_counter()
                arr = np.frombuffer(item, dtype=np.uint8).reshape((probe.height, probe.width, 3)).copy()
                t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
                t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
                with torch.inference_mode():
                    if restore_model is not None:
                        t = upscale_with_oom_retry(
                            restore_forward,
                            t,
                            scale=1,
                            initial_tile=cfg.tile_size,
                            min_tile=64,
                            overlap_lr=cfg.tile_pad,
                            device=device,
                        ).clamp(0.0, 1.0)
                        t = apply_detail_enhance(
                            t,
                            enabled=True,
                            strength_scale=RESTORE_DETAIL_SCALE,
                        )
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    curr_lr = t
                    hr = upscale_with_oom_retry(
                        sr_forward,
                        t,
                        scale=scale,
                        initial_tile=cfg.tile_size,
                        min_tile=64,
                        overlap_lr=cfg.tile_pad,
                        device=device,
                    )
                    hr = downscale_max_height(hr, cap_h, mode=RESIZE_MODE_DEFAULT)
                    _, _, hh, ww = hr.shape
                    if (ww, hh) != (out_w, out_h):
                        hr = resize_to_hw(hr, out_h, out_w, mode=RESIZE_MODE_DEFAULT).clamp(0.0, 1.0)

                    scale_hw = (hh / float(probe.height), ww / float(probe.width))
                    hr = apply_temporal_fuse(
                        tmode,
                        hr,
                        prev_hr,
                        curr_lr,
                        prev_lr,
                        scene_cut_threshold=cfg.scene_cut_threshold,
                        temporal_blend=cfg.temporal_blend,
                        scale_hw=scale_hw,
                    )
                    prev_hr = hr.detach()
                    prev_lr = curr_lr.detach()
                    hr = apply_detail_enhance(hr, enabled=cfg.detail_enhance)

                out_np = (
                    (hr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                enc_proc.stdin.write(out_np.tobytes())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                wall_s = time.perf_counter() - t0
                frame_wall_s.append(wall_s)
                count += 1
                progress.update(task, completed=min(count, est_frames))
                if cfg.benchmark_frames is not None and count <= cfg.benchmark_frames:
                    console.print(
                        f"[benchmark] frame={count}/{est_frames} wall_s={wall_s:.4f}",
                        highlight=False,
                        markup=False,
                    )
                if count == 10 and frame_wall_s:
                    avg10 = sum(frame_wall_s) / len(frame_wall_s)
                    proj_h = avg10 * est_frames / 3600.0
                    console.print(
                        f"Pace after {count} frames: {avg10:.2f}s/frame "
                        f"(~{proj_h:.1f}h total at this rate for {est_frames} frames)",
                        highlight=False,
                    )
                    if avg10 > 1.5 and device.type == "cuda":
                        console.print(
                            "[yellow]Pace is very slow — common causes: DAT + FBCNN on limited VRAM "
                            "(many tiles/frame), or source resolution very high. "
                            "Try --preset mosr and/or --restore off to approach prior runtimes.[/yellow]"
                        )
                    elif avg10 > 0.5 and device.type != "cuda":
                        console.print(
                            "[yellow]CPU inference — install GPU PyTorch or use docker-upscale.sh on ROCm.[/yellow]"
                        )

        enc_proc.stdin.close()
        dec_proc.wait()
        enc_proc.wait()
        tr.join(timeout=120)

        if dec_proc.returncode != 0:
            write_log(Path(log_path), "\n".join(dec_stderr))
            raise RuntimeError(
                f"Decoder ffmpeg failed ({dec_proc.returncode})\n{tail_stderr(dec_stderr)}"
            )
        if enc_proc.returncode != 0:
            write_log(Path(log_path), "\n".join(enc_stderr))
            raise RuntimeError(
                f"Encoder ffmpeg failed ({enc_proc.returncode})\n{tail_stderr(enc_stderr)}"
            )

        mux_argv = _mux_command(cfg.ffmpeg, partial_video, cfg.input_path, cfg.output_path, probe)
        p = subprocess.run(mux_argv, capture_output=True, text=True)
        if p.returncode != 0:
            write_log(Path(log_path), p.stderr)
            raise RuntimeError(f"Mux failed: {p.stderr}")
        if cfg.keep_logs:
            write_log(
                Path(log_path),
                "\n".join(enc_stderr + dec_stderr + ["\n--- mux argv ---\n"] + [" ".join(mux_argv)]),
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
