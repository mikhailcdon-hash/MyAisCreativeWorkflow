"""Spectral editing, like Audition's spectral frequency display and iZotope RX.

A recording is split into thousands of short slices, each broken into its frequencies (a spectrogram).
A selection is a box on that picture: from one time to another, between a low and a high pitch. Inside the
box the sound can be removed, turned up or down, or repaired (rebuilt from the sound just before and after,
which is how a cough, a phone buzz or a chair squeak is painted out of speech). Everything outside the box
is left exactly as it was; the edges of the box are softened so there are no clicks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .core import MediaError, probe, run_ffmpeg
from .noise_print import _decode

ACTIONS = ("remove", "gain", "repair", "keep_only")


def _stft(x: np.ndarray, win: np.ndarray, hop: int) -> np.ndarray:
    nfft = len(win)
    n = (len(x) - nfft) // hop + 1
    idx = np.arange(n)[:, None] * hop + np.arange(nfft)[None, :]
    return np.fft.rfft(x[idx] * win, axis=1)


def _istft(spec: np.ndarray, win: np.ndarray, hop: int, length: int) -> np.ndarray:
    nfft = len(win)
    frames = np.fft.irfft(spec, n=nfft, axis=1).astype(np.float32) * win
    out = np.zeros(length, np.float32)
    norm = np.zeros(length, np.float32)
    for i, fr in enumerate(frames):
        s = i * hop
        out[s:s + nfft] += fr
        norm[s:s + nfft] += win * win
    return out / np.maximum(norm, 1e-6)


def _ramp(n: int, a: float, b: float, soft: float) -> np.ndarray:
    """1 inside [a, b] on a 0..n-1 axis, falling smoothly to 0 over `soft` steps outside it."""
    i = np.arange(n, dtype=np.float64)
    d = np.maximum(a - i, i - b)
    if soft <= 0:
        return (d <= 0).astype(np.float32)
    w = np.clip(1 - d / soft, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)


def check_selection(s: dict[str, Any], dur: float, nyq: float) -> dict[str, Any]:
    if not isinstance(s, dict):
        raise MediaError("Each selection is {start, end, low_hz, high_hz, action}.")
    act = str(s.get("action", "remove"))
    if act not in ACTIONS:
        raise MediaError(f"Unknown action {act!r}. Options: {', '.join(ACTIONS)}.")
    try:
        start = float(s.get("start", 0))
        end = float(s.get("end", dur))
        low = float(s.get("low_hz", 0))
        high = float(s.get("high_hz", nyq))
        db = float(s.get("db", -60 if act in ("remove", "keep_only") else 0))
    except (TypeError, ValueError):
        raise MediaError("start/end are seconds and low_hz/high_hz are numbers.") from None
    start, end = max(0.0, start), min(dur, end)
    if end - start < 0.005:
        raise MediaError(f"The selection {start:g}-{end:g} s is empty or outside the {dur:.1f} s recording.")
    high = min(high, nyq)
    if not 0 <= low < high:
        raise MediaError(f"low_hz must be below high_hz (and under {nyq:.0f} Hz for this file).")
    if act == "gain" and not -80 <= db <= 24:
        raise MediaError("db for gain is between -80 and +24.")
    if act == "repair" and end - start > 2.0:
        raise MediaError("repair rebuilds short sounds (up to 2 s) from what is around them; use remove for longer.")
    return {"start": start, "end": end, "low_hz": low, "high_hz": high, "action": act, "db": db,
            "soft_ms": float(s.get("soft_ms", 15)), "soft_hz": float(s.get("soft_hz", max(20.0, (high - low) * 0.05)))}


def _edit_channel(x: np.ndarray, sr: int, sel: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Apply one selection to one channel; returns new samples and energy inside the box before/after."""
    # A narrow band held for a while (hum, a whine) needs fine pitch detail; anything else needs fine timing.
    narrow = sel["high_hz"] - sel["low_hz"] < 300 and sel["end"] - sel["start"] >= 0.4 and sel["action"] != "repair"
    N_FFT = 8192 if narrow else 2048
    HOP = N_FFT // 8
    win = np.hanning(N_FFT).astype(np.float32)
    soft_t = sel["soft_ms"] / 1000
    pad_t = 0.25 if sel["action"] == "repair" else 0.05
    a = max(0, int((sel["start"] - soft_t - pad_t) * sr) - N_FFT)
    b = min(len(x), int((sel["end"] + soft_t + pad_t) * sr) + N_FFT)
    seg = np.concatenate([np.zeros(N_FFT, np.float32), x[a:b], np.zeros(N_FFT + HOP, np.float32)])
    n = (len(seg) - N_FFT) // HOP + 1
    bins = N_FFT // 2 + 1
    t_of = lambda sec: (sec * sr - a + N_FFT - N_FFT / 2) / HOP  # frame index whose centre is at `sec`
    f_of = lambda hz: hz / (sr / N_FFT)
    lobe = 1.5  # a pure tone spreads over a couple of bins either side: take those too
    lo_b = max(0.0, f_of(sel["low_hz"]) - lobe) if sel["low_hz"] > 0 else 0.0
    hi_b = f_of(sel["high_hz"]) + lobe
    tm = _ramp(n, t_of(sel["start"]), t_of(sel["end"]), soft_t * sr / HOP)
    fm = _ramp(bins, lo_b, hi_b, f_of(sel["soft_hz"]))
    th = _ramp(n, t_of(sel["start"]), t_of(sel["end"]), 0) > 0
    fh = _ramp(bins, lo_b, hi_b, 0) > 0
    act = sel["action"]
    g = 10 ** (sel["db"] / 20)
    y = np.zeros(len(seg), np.float32)
    norm = np.zeros(len(seg), np.float32)
    before = after = 0.0
    block = n if act == "repair" else 256  # long selections go a block at a time to keep memory small
    for f0 in range(0, n, block):
        cnt = min(block, n - f0)
        idx = (f0 + np.arange(cnt))[:, None] * HOP + np.arange(N_FFT)[None, :]
        spec = np.fft.rfft(seg[idx] * win, axis=1)
        box = tm[f0:f0 + cnt, None] * fm[None, :]
        hard = th[f0:f0 + cnt, None] & fh[None, :]
        before += float(np.sum(np.abs(spec[hard]) ** 2))
        if act in ("remove", "gain"):
            spec = spec * (1 - box + box * g)
        elif act == "keep_only":  # keep the box, turn everything else in this stretch down
            spec = spec * (box + (1 - box) * g)
        else:  # repair: rebuild magnitudes across the gap from just before and just after, with natural phase
            i0 = int(np.floor(t_of(sel["start"]) - soft_t * sr / HOP)) - 2
            i1 = int(np.ceil(t_of(sel["end"]) + soft_t * sr / HOP)) + 2
            i0, i1 = max(0, i0), min(n - 1, i1)
            if i1 - i0 >= 3:
                ctx = max(2, int(0.04 * sr / HOP))
                left = np.median(np.abs(spec[max(0, i0 - ctx):i0 + 1]), 0)
                right = np.median(np.abs(spec[i1:min(n, i1 + ctx + 1)]), 0)
                u = np.linspace(0, 1, i1 - i0 + 1)[:, None]
                mag = left[None] * (1 - u) + right[None] * u
                adv = 2 * np.pi * np.arange(bins) * HOP / N_FFT
                rng = np.random.default_rng(0)
                ph = (np.angle(spec[i0]) + adv[None, :] * np.arange(i1 - i0 + 1)[:, None]
                      + rng.normal(0, 0.3, (i1 - i0 + 1, bins)))
                bx = box[i0:i1 + 1]
                spec[i0:i1 + 1] = spec[i0:i1 + 1] * (1 - bx) + mag * np.exp(1j * ph) * bx
        after += float(np.sum(np.abs(spec[hard]) ** 2))
        frames = np.fft.irfft(spec, n=N_FFT, axis=1).astype(np.float32) * win
        for i in range(cnt):
            st = (f0 + i) * HOP
            y[st:st + N_FFT] += frames[i]
            norm[st:st + N_FFT] += win * win
    y = (y / np.maximum(norm, 1e-6))[N_FFT:N_FFT + (b - a)]
    out = x.copy()
    # blend the rebuilt stretch in over a few ms at each end (the two agree there anyway)
    k = min(len(y) // 4, int(0.005 * sr)) or 1
    fade = np.ones(len(y), np.float32)
    fade[:k] = np.linspace(0, 1, k)
    fade[-k:] = np.linspace(1, 0, k)
    out[a:b] = x[a:b] * (1 - fade) + y * fade
    return out, before, after


def edit(src: Path, out: Path, selections: list[dict[str, Any]]) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no sound to edit.")
    if not selections or not isinstance(selections, list):
        raise MediaError("Give selections: a list of {start, end, low_hz, high_hz, action}.")
    if len(selections) > 200:
        raise MediaError("At most 200 selections in one go.")
    sr = min(int(info.get("sample_rate") or 48000), 48000)
    ch = max(1, min(2, int(info.get("channels") or 1)))
    data = _decode(src, sr, ch)
    dur = data.shape[1] / sr
    sels = [check_selection(s, dur, sr / 2) for s in selections]
    report = []
    for s in sels:
        tot_b = tot_a = 0.0
        for c in range(ch):
            data[c], bb, aa = _edit_channel(data[c], sr, s)
            tot_b += bb
            tot_a += aa
        change = 10 * np.log10((tot_a + 1e-12) / (tot_b + 1e-12))
        report.append({**{k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()
                          if k in ("start", "end", "low_hz", "high_hz", "action")},
                       "change_db": round(float(change), 1)})
    pcm = np.clip(data, -1, 1).T.astype(np.float32).tobytes()
    tmp = out.with_suffix(".pcm.tmp")
    tmp.write_bytes(pcm)
    try:
        args = ["-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", str(tmp)]
        if info.get("has_video"):
            args = ["-i", str(src)] + args + ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a",
                                              "libopus" if out.suffix.lower() == ".webm" else "aac",
                                              "-b:a", "192k", "-shortest"]
        else:
            from .audio_ops import audio_codec_args

            args += audio_codec_args(out)
        run_ffmpeg(args + [str(out)])
    finally:
        tmp.unlink(missing_ok=True)
    return {"selections": report}


def find_tones(src: Path, *, min_hz: float = 40, max_hz: float = 16000, top: int = 8) -> list[dict[str, Any]]:
    """Steady pitches that sit above their neighbours all the way through (hum, whine, a fridge), loudest first."""
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no sound.")
    sr = min(int(info.get("sample_rate") or 48000), 48000)
    x = _decode(src, sr, 1)[0]
    if len(x) < sr * 0.5:
        raise MediaError("The recording is too short to look for steady tones.")
    nfft = 8192
    win = np.hanning(nfft).astype(np.float32)
    n = (len(x) - nfft) // (nfft // 2) + 1
    step = max(1, n // 300)
    mags = np.array([np.abs(np.fft.rfft(x[i * nfft // 2:i * nfft // 2 + nfft] * win)) for i in range(0, n, step)])
    db = 20 * np.log10(mags + 1e-9)
    med = np.median(db, 0)  # how loud each pitch is most of the time
    low10 = np.percentile(db, 10, 0)  # and in the quietest moments: a steady tone stays up
    hz = np.fft.rfftfreq(nfft, 1 / sr)
    k = 12
    neigh = np.array([np.median(np.r_[low10[max(0, i - k):max(0, i - 2)], low10[i + 3:i + k + 1]])
                      if 0 < i < len(low10) - 1 else low10[i] for i in range(len(low10))])
    prominence = low10 - neigh
    found = []
    for i in np.argsort(-prominence):
        if prominence[i] < 10 or len(found) >= top:
            break
        if not min_hz <= hz[i] <= max_hz:
            continue
        if any(abs(hz[i] - f["hz"]) < 3 * sr / nfft for f in found):
            continue
        found.append({"hz": round(float(hz[i]), 1), "above_surroundings_db": round(float(prominence[i]), 1),
                      "level_db": round(float(med[i]), 1)})
    return found


__all__ = ["edit", "find_tones", "check_selection", "ACTIONS"]
