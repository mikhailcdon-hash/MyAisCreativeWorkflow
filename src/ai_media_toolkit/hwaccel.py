"""Graphics-card (GPU) video encoding.

Premiere and Resolve export H.264/HEVC on the graphics chip, which is many times faster than the CPU.
FFmpeg can do the same through Apple VideoToolbox (Macs), NVIDIA NVENC, Intel Quick Sync and AMD AMF.
Each encoder is tried once with a tiny test encode (an encoder can be listed by FFmpeg but have no
working hardware behind it); the first one that works is used, otherwise the CPU encoder is kept.

AI_MEDIA_HARDWARE=auto (or on) also uses the GPU for the toolkit's intermediate renders; the default for
those is off, because CPU x264 gives the best quality per megabyte for files that are edited again.
"""
from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Optional

from .core import MediaError, ffmpeg_has_encoder, find_tools

# codec key -> encoders to try, best first
CANDIDATES: dict[str, list[str]] = {
    "h264": ["h264_videotoolbox", "h264_nvenc", "h264_qsv", "h264_amf"],
    "h265": ["hevc_videotoolbox", "hevc_nvenc", "hevc_qsv", "hevc_amf"],
    "h265_10bit": ["hevc_videotoolbox", "hevc_nvenc", "hevc_qsv"],
    "av1": ["av1_nvenc", "av1_qsv", "av1_amf"],
}
TEN_BIT = {"h265_10bit"}


def _quality_args(enc: str, crf: int, ten_bit: bool) -> list[str]:
    crf = max(0, min(51, int(crf)))
    if enc.endswith("_videotoolbox"):
        q = max(1, min(100, round(110 - crf * 2.2)))
        args = ["-q:v", str(q), "-allow_sw", "0"]
        if ten_bit:
            args += ["-profile:v", "main10"]
    elif enc.endswith("_nvenc"):
        args = ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        if ten_bit:
            args += ["-profile:v", "main10"]
    elif enc.endswith("_qsv"):
        args = ["-global_quality", str(crf), "-preset", "slower"]
        if ten_bit:
            args += ["-profile:v", "main10"]
    else:  # amf
        args = ["-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf + 2), "-quality", "quality"]
    pix = "p010le" if ten_bit else ("nv12" if not enc.endswith("_videotoolbox") else "yuv420p")
    return ["-pix_fmt", pix] + args


@lru_cache(maxsize=None)
def works(enc: str) -> bool:
    """True if this FFmpeg encoder actually runs on this machine (a 2-frame test encode)."""
    if not ffmpeg_has_encoder(enc):
        return False
    exe = find_tools().ffmpeg
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=256x256:rate=30:duration=0.1", "-frames:v", "2", "-c:v", enc,
                            "-f", "null", "-"], capture_output=True, timeout=20)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def pick(key: str) -> Optional[str]:
    for enc in CANDIDATES.get(key, []):
        if works(enc):
            return enc
    return None


def mode(requested: Optional[str] = None) -> str:
    m = (requested or os.environ.get("AI_MEDIA_HARDWARE") or "off").strip().lower()
    m = {"gpu": "on", "true": "on", "yes": "on", "1": "on", "cpu": "off", "false": "off", "no": "off", "0": "off"}.get(m, m)
    if m not in ("auto", "on", "off"):
        raise MediaError("hardware is auto (graphics card if it works, else CPU), on (graphics card only) or off.")
    return m


def video_args(key: str, crf: int, requested: Optional[str] = None) -> Optional[tuple[str, list[str]]]:
    """(encoder, ffmpeg video args) for a GPU encode of codec `key`, or None to use the CPU."""
    m = mode(requested)
    if m == "off" or key not in CANDIDATES:
        if m == "on" and key not in CANDIDATES:
            raise MediaError(f"There's no graphics-card encoder for {key}; use hardware 'off' or 'auto'.")
        return None
    enc = pick(key)
    if enc is None:
        if m == "on":
            raise MediaError("No working graphics-card video encoder was found on this machine "
                             "(looked for Apple VideoToolbox, NVIDIA NVENC, Intel Quick Sync, AMD AMF).")
        return None
    args = ["-c:v", enc] + _quality_args(enc, crf, key in TEN_BIT)
    if "hevc" in enc:
        args += ["-tag:v", "hvc1"]
    return enc, args


def status() -> dict:
    found = {k: pick(k) for k in CANDIDATES}
    return {"default_for_export": "auto", "intermediate_renders": mode(None),
            "encoders": {k: (v or "CPU only") for k, v in found.items()}}


__all__ = ["video_args", "pick", "works", "status", "mode", "CANDIDATES"]
