"""Multicam editing, like Premiere's and Resolve's multicam: line up several camera angles of the same moment
by their sound, then cut between them, either where you say or automatically (whoever is loudest on their own
camera, which follows the speaker in a podcast or interview, or a steady rotation)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .core import MediaError, _need, find_tools, probe

SR = 8000  # analysis sample rate


def _audio(path: Path, seconds: Optional[float] = None) -> np.ndarray:
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    cmd = [exe, "-v", "error", "-i", str(path)]
    if seconds:
        cmd += ["-t", f"{seconds:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def _envelope(x: np.ndarray, hop: int = 80) -> np.ndarray:
    """Onset strength, 100 values a second: spectral flux (how much new sound starts, band by band), which
    lines up well between microphones even when each mic hears different people louder."""
    win = 256
    n = (len(x) - win) // hop
    if n < 4:
        return np.zeros(max(n, 1), np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(win)[None, :]
    mag = np.log1p(40 * np.abs(np.fft.rfft(frames, axis=1)))
    flux = np.maximum(np.diff(mag, axis=0, prepend=mag[:1]), 0)
    # each band counts equally, so one loud voice doesn't swamp the rest
    flux = flux / (flux.mean(0, keepdims=True) + 1e-6)
    d = flux.mean(1)
    z = (d - d.mean()) / (d.std() + 1e-9)
    return np.clip(z, -1, 4).astype(np.float32)


def find_offset(ref: np.ndarray, other: np.ndarray, max_offset: float) -> tuple[float, float]:
    """Seconds that `other` starts after `ref` (negative: before), and a 0-1 confidence."""
    a, b = _envelope(ref), _envelope(other)
    if not a.any() or not b.any():
        return 0.0, 0.0
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lags = np.concatenate([np.arange(0, n // 2), np.arange(-n // 2, 0)])
    lim = int(max_offset * 100)
    ok = np.abs(lags) <= lim
    cc = np.where(ok, cc, -np.inf)
    i = int(np.argmax(cc))
    overlap = min(len(a), len(b))
    peak = cc[i] / max(1, overlap)
    second = np.sort(cc[ok])[-30:]
    conf = float(np.clip((cc[i] - np.median(second)) / (abs(cc[i]) + 1e-9), 0, 1)) if np.isfinite(cc[i]) else 0.0
    conf = float(np.clip(conf * 0.5 + min(1.0, max(0.0, peak)) * 0.5, 0, 1))
    return lags[i] / 100.0, conf


def _loudness(x: np.ndarray, step: float) -> np.ndarray:
    hop = int(SR * step)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    return 20 * np.log10(rms)


def auto_cuts(audios: list[np.ndarray], offsets: list[float], durations: list[float], t0: float, t1: float,
              *, min_shot: float, wide: Optional[int], step: float = 0.25) -> list[tuple[float, int]]:
    """Pick, every `step` seconds, the angle whose own microphone is loudest compared with its usual level."""
    times = np.arange(t0, t1, step)
    scores = np.full((len(audios), len(times)), -np.inf)
    for i, (x, off, dur) in enumerate(zip(audios, offsets, durations)):
        L = _loudness(x, step)
        if len(L) == 0:
            continue
        base = np.median(L)
        idx = ((times - off) / step).astype(int)
        have = (idx >= 0) & (idx < len(L)) & (times - off < dur)
        s = np.full(len(times), -np.inf)
        s[have] = L[idx[have]] - base
        scores[i] = s
    # smooth over ~1 s so single words don't flip the camera
    k = max(1, int(1.0 / step))
    ker = np.ones(k) / k
    for i in range(len(audios)):
        fin = np.isfinite(scores[i])
        sm = np.convolve(np.where(fin, scores[i], -60), ker, "same")
        scores[i] = np.where(fin, sm, -np.inf)
    best = scores.argmax(0)
    if wide is not None:  # nobody clearly louder: go to the wide shot
        top = np.sort(scores, 0)
        unclear = (top[-1] - top[-2]) < 3 if len(audios) > 1 else np.zeros(len(times), bool)
        best = np.where(unclear & np.isfinite(scores[wide]), wide, best)
    cuts: list[tuple[float, int]] = []
    for t, a in zip(times, best):
        if not cuts or (a != cuts[-1][1] and t - cuts[-1][0] >= min_shot):
            cuts.append((float(t), int(a)))
    return cuts


def build(inputs: list[Path], out: Path, *, cuts: Optional[list[dict[str, Any]]] = None, mode: str = "auto",
          every: float = 4.0, min_shot: float = 2.0, wide: Optional[int] = None, offsets: Optional[list[float]] = None,
          audio_from: int = 1, max_offset: float = 60.0, crf: int = 18, preset: str = "medium") -> dict[str, Any]:
    if len(inputs) < 2:
        raise MediaError("Multicam needs at least two camera angles.")
    if len(inputs) > 9:
        raise MediaError("Multicam takes up to 9 angles.")
    infos = [probe(p) for p in inputs]
    for p, inf in zip(inputs, infos):
        if not inf.get("has_video"):
            raise MediaError(f"{p.name} has no picture.")
    durs = [float(i.get("duration") or 0) for i in infos]
    n = len(inputs)
    if not 1 <= audio_from <= n:
        raise MediaError(f"audio_from is an angle number from 1 to {n}.")
    if wide is not None and not 1 <= wide <= n:
        raise MediaError(f"wide is an angle number from 1 to {n}.")
    confidence: list[Optional[float]] = [1.0] + [None] * (n - 1)
    audios = [_audio(p) if inf.get("has_audio") else np.zeros(0, np.float32) for p, inf in zip(inputs, infos)]
    if offsets is not None:
        if len(offsets) != n:
            raise MediaError(f"offsets needs one number per angle ({n}), seconds each starts after angle 1.")
        offs = [float(o) for o in offsets]
    else:
        if not len(audios[0]):
            raise MediaError(f"Angle 1 ({inputs[0].name}) has no sound to line the others up with. "
                             "Give offsets instead.")
        offs = [0.0]
        for i in range(1, n):
            if not len(audios[i]):
                raise MediaError(f"{inputs[i].name} has no sound to sync by. Give offsets instead.")
            o, c = find_offset(audios[0], audios[i], max_offset)
            offs.append(o)
            confidence[i] = round(c, 2)
    # the time span covered by angle 1 and the audio angle
    t0 = max(0.0, offs[audio_from - 1])
    t1 = min(durs[0], offs[audio_from - 1] + durs[audio_from - 1])
    if t1 - t0 < 0.5:
        raise MediaError("The angles barely overlap in time once lined up.")
    if cuts:
        plan = []
        for c in cuts:
            if not isinstance(c, dict) or "angle" not in c:
                raise MediaError('cuts is a list like [{"at": 0, "angle": 1}, {"at": 12.5, "angle": 2}] '
                                 "(at = seconds on angle 1's clock).")
            a = int(c["angle"])
            if not 1 <= a <= n:
                raise MediaError(f"Cut angle {a} doesn't exist; angles are 1 to {n}.")
            plan.append((float(c.get("at", 0)), a - 1))
        plan.sort()
        plan[0] = (t0, plan[0][1]) if plan[0][0] <= t0 else plan[0]
        if plan[0][0] > t0:
            plan.insert(0, (t0, plan[0][1]))
    elif mode == "cycle":
        if every < 0.5:
            raise MediaError("every must be at least 0.5 seconds.")
        plan, t, a = [], t0, 0
        while t < t1:
            plan.append((t, a % n))
            t += every
            a += 1
    elif mode == "auto":
        if not any(len(x) for x in audios):
            raise MediaError("Automatic switching listens to each camera's sound, and none has any. "
                             "Use mode 'cycle' or give cuts.")
        plan = auto_cuts(audios, offs, durs, t0, t1, min_shot=min_shot, wide=None if wide is None else wide - 1)
    else:
        raise MediaError("mode is auto (follow the loudest camera), cycle (switch every `every` seconds), "
                         "or give cuts.")
    # segments, clipped to where each angle has footage (fall back to angle 1 / audio angle when it doesn't)
    segs: list[tuple[float, float, int]] = []
    plan = [(max(t0, s), a) for s, a in plan if s < t1]
    for k, (s, a) in enumerate(plan):
        e = plan[k + 1][0] if k + 1 < len(plan) else t1
        if e - s < 0.04:
            continue
        lo, hi = offs[a], offs[a] + durs[a]
        fb = audio_from - 1  # where an angle has no footage yet (or any more), show the audio angle
        pieces = [(s, min(e, lo), fb), (max(s, lo), min(e, hi), a), (max(s, hi), e, fb)]
        for ps, pe, pa in pieces:
            if pe - ps < 0.04:
                continue
            if segs and segs[-1][2] == pa and abs(segs[-1][1] - ps) < 1e-6:
                segs[-1] = (segs[-1][0], pe, pa)
            else:
                segs.append((ps, pe, pa))
    W, H = int(infos[0]["width"]), int(infos[0]["height"])
    fps = float(infos[0].get("fps") or 30) or 30.0
    # each shot is its own seeked input, so long recordings aren't buffered in memory
    cmd = [_need(find_tools().ffmpeg, "ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error"]
    parts = []
    for j, (s, e, a) in enumerate(segs):
        cmd += ["-ss", f"{s - offs[a]:.4f}", "-t", f"{e - s:.4f}", "-i", str(inputs[a])]
        parts.append(f"[{j}:v]setpts=PTS-STARTPTS,scale={W}:{H}:force_original_aspect_ratio=decrease,"
                     f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[s{j}]")
    parts.append("".join(f"[s{j}]" for j in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0[v]")
    ai = audio_from - 1
    maps = ["-map", "[v]"]
    if infos[ai].get("has_audio"):
        cmd += ["-ss", f"{t0 - offs[ai]:.4f}", "-t", f"{t1 - t0:.4f}", "-i", str(inputs[ai])]
        maps += ["-map", f"{len(segs)}:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-filter_complex", ";".join(parts), *maps, "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-movflags", "+faststart", "-shortest", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise MediaError("Multicam render failed: " + "\n".join(r.stderr.strip().splitlines()[-6:]))
    return {"offsets": [round(o, 3) for o in offs], "sync_confidence": confidence,
            "span": [round(t0, 3), round(t1, 3)],
            "shots": [{"start": round(s - t0, 2), "end": round(e - t0, 2), "angle": a + 1} for s, e, a in segs]}
