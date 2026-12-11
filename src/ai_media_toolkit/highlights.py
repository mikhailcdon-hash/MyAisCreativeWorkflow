"""Find the interesting parts of a long video: movement, loudness and shot changes over time, and a highlight
reel built from the best moments (cut on quiet points, so words aren't chopped in half)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .core import MediaError, find_tools, probe

STEP = 0.5  # seconds per analysis bucket


def _pipe(args: list[str]) -> subprocess.Popen:
    exe = find_tools().ffmpeg
    if not exe:
        raise MediaError("ffmpeg is not installed.")
    return subprocess.Popen([exe, "-hide_banner", "-nostdin", "-loglevel", "error", *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _motion(src: Path, n: int) -> tuple[np.ndarray, list[float]]:
    """Mean frame-to-frame change per bucket (0..1) and the times where a new shot starts."""
    w, h = 160, 90
    proc = _pipe(["-i", str(src), "-an", "-vf", f"fps={1 / STEP},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    size = w * h * 3
    motion = np.zeros(n, np.float32)
    cuts: list[float] = []
    prev = prev_hist = None
    k = 0
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        gray = f.astype(np.float32).mean(2) / 255
        q = (f // 32).astype(np.int32)
        hist = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512) / (w * h)
        if prev is not None and k < n:
            motion[k] = float(np.abs(gray - prev).mean())
            if 0.5 * np.abs(hist - prev_hist).sum() > 0.3:
                cuts.append(round(k * STEP, 2))
                motion[k] = motion[k - 1] if k else 0  # a cut is not movement
        prev, prev_hist = gray, hist
        k += 1
    proc.communicate()
    if k > 1 and n > 0:
        motion[0] = motion[1] if n > 1 else motion[0]
    return motion, cuts


def _loudness(src: Path, n: int) -> Optional[np.ndarray]:
    """RMS level per bucket in dBFS (None when there is no sound)."""
    sr = 8000
    proc = _pipe(["-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
    raw, _ = proc.communicate()
    if not raw:
        return None
    a = np.frombuffer(raw[: len(raw) // 4 * 4], np.float32)
    per = int(sr * STEP)
    m = min(n, len(a) // per)
    if m == 0:
        return None
    rms = np.sqrt((a[: m * per].reshape(m, per) ** 2).mean(1) + 1e-12)
    out = np.full(n, -90.0, np.float32)
    out[:m] = 20 * np.log10(rms)
    return out


def signals(src: Path) -> dict[str, Any]:
    info = probe(src)
    if info.get("kind") != "video" and not info.get("width"):
        raise MediaError(f"{src.name} is not a video.")
    dur = float(info.get("duration") or 0)
    if dur <= 0:
        raise MediaError(f"Couldn't read the length of {src.name}.")
    n = max(1, int(np.ceil(dur / STEP)))
    motion, cuts = _motion(src, n)
    loud = _loudness(src, n) if info.get("has_audio") else None
    return {"duration": dur, "motion": motion, "loudness": loud, "cuts": cuts, "n": n}


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def interest(sig: dict[str, Any], focus: str = "auto") -> np.ndarray:
    weights = {"auto": (1.0, 1.0), "action": (1.6, 0.4), "loud": (0.4, 1.6), "speech": (0.3, 1.2)}
    if focus not in weights:
        raise MediaError("focus must be auto, action, loud or speech.")
    wm, wa = weights[focus]
    score = wm * _z(np.log1p(sig["motion"] * 50))
    if sig["loudness"] is not None:
        loud = np.clip(sig["loudness"], -60, 0)
        score = score + wa * _z(loud)
        score[loud < -50] -= 1.0  # silence is rarely a highlight
    for c in sig["cuts"]:  # a little bonus around new shots, for variety
        k = int(c / STEP)
        score[max(0, k - 1): k + 2] += 0.3
    return score


def _snap(t: float, loud: Optional[np.ndarray], dur: float, reach: float = 0.75) -> float:
    """Move a cut point to the quietest moment nearby, so it doesn't land mid-word."""
    if loud is None:
        return min(max(t, 0.0), dur)
    k = int(round(t / STEP))
    r = int(reach / STEP)
    lo, hi = max(0, k - r), min(len(loud), k + r + 1)
    if hi <= lo:
        return min(max(t, 0.0), dur)
    best = lo + int(np.argmin(loud[lo:hi]))
    if k < len(loud) and loud[best] > loud[k] - 3:  # nothing clearly quieter nearby: keep the cut where it is
        return min(max(t, 0.0), dur)
    return min(max(best * STEP, 0.0), dur)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def pick_highlights(sig: dict[str, Any], total: float, segment: float, focus: str = "auto"
                    ) -> list[tuple[float, float]]:
    """Choose moments worth `total` seconds. A moment is a stretch of high interest (at least 1 s, at most
    `segment` s); the threshold is lowered until there is enough, then the best moments are kept."""
    dur = sig["duration"]
    if total >= dur:
        raise MediaError(f"The video is only {dur:.1f}s long, so a {total:.0f}s highlight would be all of it.")
    if segment < 1:
        raise MediaError("segment should be at least 1 second.")
    score = interest(sig, focus)
    n = len(score)
    k = 2  # smooth over a second so single spikes don't win
    sm = np.convolve(np.pad(score, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    order = np.argsort(-sm)
    seg_b = max(2, int(round(segment / STEP)))
    min_b = 2
    m = max(min_b, int(total / STEP))
    moments: list[tuple[int, int, float]] = []
    while True:
        mask = np.zeros(n, bool)
        mask[order[:m]] = True
        for a, b in _runs(~mask):  # close gaps under a second
            if 0 < a and b < n and b - a <= 2:
                mask[a:b] = True
        moments = []
        for a, b in _runs(mask):
            if b - a < min_b:
                continue
            # a long stretch becomes several moments; later pieces rank a little lower, for variety
            pieces = max(1, int(round((b - a) / seg_b)))
            cuts = np.linspace(a, b, pieces + 1).astype(int)
            ranked = sorted(zip(cuts[:-1], cuts[1:]), key=lambda ab: -sm[ab[0]:ab[1]].mean())
            for r, (pa, pb) in enumerate(ranked):
                if pb - pa >= min_b:
                    moments.append((int(pa), int(pb), float(sm[pa:pb].mean()) - 0.4 * r))
        if sum(b - a for a, b, _ in moments) * STEP >= total - 0.25 or m >= n:
            break
        m = min(n, int(m * 1.25) + 1)
    moments.sort(key=lambda x: -x[2])
    chosen: list[tuple[float, float]] = []
    got = 0.0
    for a, b, _ in moments:
        left = total - got
        if left < 1.0:
            break
        length = min((b - a) * STEP, left)
        t0 = _snap(a * STEP, sig["loudness"], dur, 0.5)
        t1 = _snap(t0 + length, sig["loudness"], dur, 0.5)
        if not (0.6 * length <= t1 - t0 <= length + 0.6):
            t0, t1 = a * STEP, min(dur, a * STEP + length)
        chosen.append((round(float(t0), 2), round(float(t1), 2)))
        got += t1 - t0
    if not chosen:
        raise MediaError("Couldn't find any moments that stand out. Try a different focus or a shorter duration.")
    chosen.sort()
    merged: list[tuple[float, float]] = []
    for a, b in chosen:
        if merged and a <= merged[-1][1] + 0.1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def timeline_summary(sig: dict[str, Any], buckets: int = 40, focus: str = "auto") -> dict[str, Any]:
    """A compact view of a video for planning edits: energy over time, shot changes, quiet stretches and peaks."""
    dur, n = sig["duration"], sig["n"]
    score = interest(sig, focus)
    edges = np.linspace(0, n, min(buckets, n) + 1).astype(int)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        row: dict[str, Any] = {"start": round(float(a * STEP), 1), "end": round(float(min(b * STEP, dur)), 1),
                               "interest": round(float(score[a:b].mean()), 2),
                               "motion": round(float(sig["motion"][a:b].mean()) * 100, 1)}
        if sig["loudness"] is not None:
            row["loudness_db"] = round(float(sig["loudness"][a:b].mean()), 1)
        rows.append(row)
    top = np.argsort(-score)[: max(3, n // 20)]
    peaks: list[float] = []
    for k in sorted(top, key=lambda k: -score[k]):
        t = round(float(k * STEP), 1)
        if all(abs(t - p) > 3 for p in peaks):
            peaks.append(t)
        if len(peaks) == 5:
            break
    quiet = []
    if sig["loudness"] is not None:
        q = sig["loudness"] < -45
        k = 0
        while k < n:
            if q[k]:
                j = k
                while j < n and q[j]:
                    j += 1
                if (j - k) * STEP >= 1.5:
                    quiet.append([round(float(k * STEP), 1), round(float(min(j * STEP, dur)), 1)])
                k = j
            else:
                k += 1
    return {"duration": round(dur, 2), "shots": len(sig["cuts"]) + 1, "shot_changes": sig["cuts"][:100],
            "peaks": sorted(peaks), "quiet_stretches": quiet[:50], "timeline": rows,
            "note": "interest is relative to this video (0 = average); motion is % pixel change per half second"}
