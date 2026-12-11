"""Noise reduction from a noise print, like Audition's "Capture Noise Print" + "Noise Reduction (process)".

The noise print is the average spectrum of a stretch that holds only noise (a second of room tone before
someone speaks). Every short slice of the recording is then compared with it, and frequencies that are no
louder than the noise are turned down, smoothly over time and frequency so it doesn't sound watery.
With no stretch given, the quietest slices of the file are used as the print.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .core import MediaError, _need, find_tools, probe, run_ffmpeg

N_FFT = 2048
HOP = 512


def _decode(src: Path, sr: int, channels: int) -> np.ndarray:
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    res = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src), "-vn",
                          "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    if res.returncode != 0:
        raise MediaError(f"Couldn't read the sound of {src.name}: {res.stderr.decode('utf-8', 'replace')[-200:]}")
    data = np.frombuffer(res.stdout, np.float32)
    return data.reshape(-1, channels).T.copy()  # channels x samples


def _frames_mag(x: np.ndarray, win: np.ndarray, start: int, count: int) -> np.ndarray:
    idx = start * HOP + np.arange(count)[:, None] * HOP + np.arange(N_FFT)[None, :]
    seg = x[idx] * win
    return np.abs(np.fft.rfft(seg, axis=1)).astype(np.float32)


def noise_profile(x: np.ndarray, sr: int, noise_range: Optional[tuple[float, float]]) -> np.ndarray:
    """Average magnitude spectrum of the noise (bins,), from a time range or the quietest slices."""
    win = np.hanning(N_FFT).astype(np.float32)
    n_frames = max(0, (len(x) - N_FFT) // HOP + 1)
    if n_frames < 4:
        raise MediaError("The recording is too short to learn its noise from.")
    if noise_range:
        a, b = noise_range
        f0 = max(0, int(a * sr / HOP))
        f1 = min(n_frames, max(f0 + 1, int((b * sr - N_FFT) / HOP) + 1))
        if f1 - f0 < 3:
            raise MediaError("The noise sample is too short: give at least a quarter of a second of noise only.")
        return _frames_mag(x, win, f0, f1 - f0).mean(0)
    # quietest 10% of slices (by energy) as the print
    step = max(1, n_frames // 4000)
    picks = np.arange(0, n_frames, step)
    energy = np.array([float(np.mean(x[i * HOP:i * HOP + N_FFT] ** 2)) for i in picks])
    k = max(8, len(picks) // 10)
    quiet = picks[np.argsort(energy)[:k]]
    mags = np.concatenate([_frames_mag(x, win, int(i), 1) for i in quiet])
    return np.median(mags, 0)


def reduce_channel(x: np.ndarray, sr: int, profile: np.ndarray, reduction_db: float, sensitivity: float) -> np.ndarray:
    win = np.hanning(N_FFT).astype(np.float32)
    pad = N_FFT
    xp = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(pad + HOP, np.float32)])
    n_frames = (len(xp) - N_FFT) // HOP + 1
    out = np.zeros(len(xp), np.float32)
    norm = np.zeros(len(xp), np.float32)
    floor = 10 ** (-abs(reduction_db) / 20)
    thresh = profile * sensitivity
    prev = np.ones_like(profile)
    kernel = np.array([0.25, 0.5, 0.25], np.float32)
    block = 1024
    rel = np.exp(-HOP / (sr * 0.08))  # gains recover over ~80 ms, which avoids "watery" artefacts
    for b0 in range(0, n_frames, block):
        cnt = min(block, n_frames - b0)
        idx = (b0 + np.arange(cnt))[:, None] * HOP + np.arange(N_FFT)[None, :]
        spec = np.fft.rfft(xp[idx] * win, axis=1)
        mag = np.abs(spec)
        # soft gate: 1 well above the noise, the floor at or below it
        ratio = mag / np.maximum(thresh, 1e-9)
        g = np.clip((ratio - 1.0) / 2.0, 0.0, 1.0)
        g = floor + (1 - floor) * g ** 0.5
        g = np.apply_along_axis(lambda r: np.convolve(r, kernel, "same"), 1, g)
        for i in range(cnt):  # quick attack, slower release over time
            gi = g[i]
            gi = np.where(gi < prev, prev * rel + gi * (1 - rel), gi)
            g[i] = gi
            prev = gi
        frames = np.fft.irfft(spec * g, n=N_FFT, axis=1).astype(np.float32) * win
        for i in range(cnt):
            s = (b0 + i) * HOP
            out[s:s + N_FFT] += frames[i]
            norm[s:s + N_FFT] += win * win
    out = out / np.maximum(norm, 1e-6)
    return out[pad:pad + len(x)]


def reduce_noise(src: Path, out: Path, *, noise_start: Optional[float] = None, noise_end: Optional[float] = None,
                 reduction_db: float = 18.0, sensitivity: float = 2.0) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no sound to clean.")
    if not 1 <= reduction_db <= 60:
        raise MediaError("reduction_db is how far to turn the noise down, 1 to 60 (12-24 sounds natural).")
    if not 0.5 <= sensitivity <= 6:
        raise MediaError("sensitivity is 0.5 to 6: higher removes more, but can thin out quiet speech.")
    sr = int(info.get("sample_rate") or 48000)
    sr = min(sr, 48000)
    ch = max(1, min(2, int(info.get("channels") or 1)))
    data = _decode(src, sr, ch)
    rng = None
    if noise_start is not None or noise_end is not None:
        a = float(noise_start or 0)
        b = float(noise_end if noise_end is not None else a + 1.0)
        if b <= a:
            raise MediaError("noise_end must be after noise_start.")
        rng = (a, b)
    mono = data.mean(0)
    profile = noise_profile(mono, sr, rng)
    cleaned = np.stack([reduce_channel(c, sr, profile, reduction_db, sensitivity) for c in data])
    cleaned = np.clip(cleaned, -1, 1).T.astype(np.float32).tobytes()
    tmp_pcm = out.with_suffix(".pcm.tmp")
    tmp_pcm.write_bytes(cleaned)
    try:
        args = ["-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", str(tmp_pcm)]
        if info.get("has_video"):
            args = ["-i", str(src)] + args + ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a",
                                              "libopus" if out.suffix.lower() == ".webm" else "aac",
                                              "-b:a", "192k", "-shortest"]
        else:
            from .audio_ops import audio_codec_args

            args += audio_codec_args(out)
        run_ffmpeg(args + [str(out)])
    finally:
        tmp_pcm.unlink(missing_ok=True)
    before = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    after_mono = np.frombuffer(cleaned, np.float32).reshape(-1, ch).mean(1)
    after = float(np.sqrt(np.mean(after_mono ** 2)) + 1e-12)
    noise_level = float(20 * np.log10(np.sqrt(np.mean(profile ** 2)) / (N_FFT / 4) + 1e-12))
    return {"noise_print": f"{rng[0]:g}-{rng[1]:g}s" if rng else "quietest parts of the file",
            "level_change_db": round(float(20 * np.log10(after / before)), 1), "noise_level_db": round(noise_level, 1)}
