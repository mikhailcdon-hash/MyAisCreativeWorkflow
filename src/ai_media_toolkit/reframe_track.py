"""Auto-reframe: crop a video to another aspect ratio (16:9 -> 9:16 and back) while following the action.

The clip is sampled a few times a second. Each sample gets an interest map made of movement, detail and
skin tones (people), the crop window goes where most of the interest is, and the path is smoothed within each
shot (jumps are allowed only at scene cuts), so the result moves like a camera operator, not a jittery tracker."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .core import MediaError, find_tools, probe, run_ffmpeg
from .video_ops import even


def parse_aspect(aspect: str) -> float:
    try:
        a, b = (float(v) for v in str(aspect).replace("/", ":").split(":"))
        if a <= 0 or b <= 0:
            raise ValueError
        return a / b
    except ValueError:
        raise MediaError(f"aspect should look like '9:16', '1:1', '4:5' or '16:9', got {aspect!r}.") from None


_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _norm(a: np.ndarray) -> np.ndarray:
    hi = np.percentile(a, 99) if a.size else 0
    return np.clip(a / hi, 0, 1) if hi > 1e-6 else np.zeros_like(a)


def interest_map(frame: np.ndarray, prev_gray: Optional[np.ndarray], people: float = 1.0, motion: float = 1.0,
                 detail: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Interest for one frame (h x w x 3, 0..1): movement since the previous sample, detail and skin tones."""
    gray = frame @ _LUMA
    diff = np.abs(gray - prev_gray) if prev_gray is not None else np.zeros_like(gray)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    r, g, b = frame[..., 0], frame[..., 1], frame[..., 2]
    cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = ((cb > 77 / 255) & (cb < 127 / 255) & (cr > 133 / 255) & (cr < 173 / 255) & (gray > 0.15)).astype(np.float32)
    return motion * _norm(diff) + detail * _norm(gx + gy) + people * skin, gray


def _histogram(frame: np.ndarray) -> np.ndarray:
    q = (frame * 7.999).astype(np.int32)
    h = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512).astype(np.float32)
    return h / max(h.sum(), 1)


def analyze(src: Path, rate: float, width: int, horizontal: bool, weights: tuple[float, float, float]
            ) -> tuple[np.ndarray, np.ndarray]:
    """Stream sampled frames from ffmpeg (so long videos don't fill memory) and keep only what tracking needs:
    an interest profile along the moving axis and a colour histogram per sample."""
    info = probe(src)
    W, H = int(info.get("width") or 0), int(info.get("height") or 0)
    w = width
    h = max(2, int(round(H * w / W / 2)) * 2)
    exe = find_tools().ffmpeg
    if not exe:
        raise MediaError("ffmpeg is not installed.")
    cmd = [exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src), "-an",
           "-vf", f"fps={rate},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = w * h * 3
    profiles, hists = [], []
    prev = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
            m, prev_new = interest_map(frame, prev, *weights)
            prev = prev_new
            profiles.append(m.sum(axis=0) if horizontal else m.sum(axis=1))
            hists.append(_histogram(frame))
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        proc.wait()
    if not profiles:
        raise MediaError("Couldn't read frames: " + err[-400:])
    prof = np.stack(profiles)
    if len(prof) > 1 and weights[1]:  # the first sample has no movement: borrow the second's
        prof[0] = 0.5 * (prof[0] + prof[1])
    return prof, np.stack(hists)


def scene_cuts(hists: np.ndarray, threshold: float = 0.3) -> list[int]:
    """Sample indices where a new shot starts (big change in the colour histogram)."""
    if len(hists) < 2:
        return []
    d = 0.5 * np.abs(np.diff(hists, axis=0)).sum(1)
    return [i + 1 for i, v in enumerate(d) if v > threshold]


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if len(x) < 3 or sigma <= 0:
        return x
    k = np.arange(-int(3 * sigma) - 1, int(3 * sigma) + 2)
    ker = np.exp(-0.5 * (k / sigma) ** 2)
    ker /= ker.sum()
    pad = len(k) // 2
    # odd reflection keeps a steady pan steady right up to the ends of the shot
    xp = np.pad(x, pad, mode="reflect", reflect_type="odd") if pad < len(x) else np.pad(x, pad, mode="edge")
    return np.convolve(xp, ker, mode="same")[pad:-pad]


def _median(x: np.ndarray, size: int = 5) -> np.ndarray:
    if len(x) < size:
        return x
    pad = size // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + size]) for i in range(len(x))])


def track_path(maps: np.ndarray, window: float, cuts: list[int], rate: float, smoothness: float = 1.0,
               hold: float = 0.08) -> np.ndarray:
    """Centre of the crop window (0..1 along the moving axis) for each sample. maps: (n, length) profiles."""
    n, length = maps.shape
    win = max(1, int(round(window * length)))
    if win >= length:
        return np.full(n, 0.5)
    prior = 1 - 0.3 * np.abs(np.linspace(-1, 1, length))  # a little pull towards the middle
    centres = np.empty(n)
    for k in range(n):
        prof = maps[k] * prior
        cs = np.concatenate([[0], np.cumsum(prof)])
        sums = cs[win:] - cs[:-win]
        if sums.max() <= 1e-6:
            centres[k] = 0.5
        else:
            start = int(sums.argmax())
            part = prof[start:start + win]  # centre on the interest inside the best window, not its edge
            centres[k] = (start + (part * np.arange(win)).sum() / max(part.sum(), 1e-6) + 0.5) / length
    half = window / 2
    out = np.empty(n)
    bounds = [0, *[c for c in cuts if 0 < c < n], n]
    for a, b in zip(bounds, bounds[1:]):
        seg = _median(centres[a:b], 5)
        seg = _smooth(seg, smoothness * rate)
        if len(seg) and seg.max() - seg.min() < hold:  # barely moves: lock it like a tripod shot
            seg = np.full_like(seg, float(np.median(seg)))
        out[a:b] = seg
    return np.clip(out, half, 1 - half)


def auto_reframe(src: Path, out: Path, tmp, *, aspect: str = "9:16", width: Optional[int] = None,
                 height: Optional[int] = None, smoothness: float = 1.0, follow: str = "auto",
                 crf: int = 18, audio_filter: Optional[str] = None) -> dict[str, Any]:
    weights = {"auto": (1.0, 1.0, 0.5), "people": (2.0, 0.6, 0.3), "motion": (0.3, 2.0, 0.3), "center": (0, 0, 0)}
    if follow not in weights:
        raise MediaError("follow must be auto, people, motion or center.")
    info = probe(src)
    W, H = int(info.get("width") or 0), int(info.get("height") or 0)
    dur = float(info.get("duration") or 0)
    fps = float(info.get("fps") or 30) or 30
    if not W or not H:
        raise MediaError(f"{src.name} has no video stream.")
    ta = parse_aspect(aspect)
    sa = W / H
    if abs(ta - sa) < 0.01:
        raise MediaError(f"{src.name} is already {aspect}.")
    horizontal = ta < sa  # crop the width, window slides left/right
    cw, ch = (even(H * ta), H) if horizontal else (W, even(W / ta))
    cw, ch = min(cw, W - W % 2), min(ch, H - H % 2)
    rate = 6.0 if dur <= 20 else 4.0 if dur <= 300 else 2.0
    profiles, hists = analyze(src, rate, 192 if dur > 300 else 256, horizontal, weights[follow])
    cuts = scene_cuts(hists)
    window = cw / W if horizontal else ch / H
    if follow == "center":
        path = np.full(len(profiles), 0.5)
    else:
        path = track_path(profiles, window, cuts, rate, smoothness)
    span = (W - cw) if horizontal else (H - ch)
    pos = np.clip(np.rint(path * (W if horizontal else H) - (cw if horizontal else ch) / 2), 0, span)
    times = (np.arange(len(pos)) + 0.5) / rate
    # one command per output frame, interpolated between samples (and stepped at cuts)
    step = 1 / min(fps, 60)
    t_out = np.arange(0, max(dur, step), step)
    cut_times = [c / rate for c in cuts]
    vals = np.interp(t_out, times, pos)
    for ct in cut_times:  # no slide across a cut: take the new shot's position straight away
        k = int(np.searchsorted(times, ct))
        if k < len(pos):
            vals[(t_out >= ct - step) & (t_out < times[k])] = pos[k]
    axis = "x" if horizontal else "y"
    cmd_file = tmp(".cmd")
    cmd_file.write_text("".join(f"{t:.3f} crop {axis} {int(v)};\n" for t, v in zip(t_out, vals)))
    x0, y0 = (int(vals[0]), 0) if horizontal else (0, int(vals[0]))
    ow = even(width) if width else None
    oh = even(height) if height else None
    if ow and not oh:
        oh = even(ow / ta)
    if oh and not ow:
        ow = even(oh * ta)
    scale = f",scale={ow}:{oh}:flags=lanczos" if ow else ""
    path_esc = str(cmd_file).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf = f"sendcmd=f='{path_esc}',crop=w={cw}:h={ch}:x={x0}:y={y0}{scale},setsar=1"
    args = ["-i", str(src), "-vf", vf, "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p"]
    if info.get("has_audio"):
        args += (["-af", audio_filter] if audio_filter else []) + ["-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-an"]
    run_ffmpeg([*args, "-movflags", "+faststart", str(out)])
    moves = float(np.abs(np.diff(pos)).sum()) / max(span, 1) if len(pos) > 1 else 0.0
    return {"crop": {"width": cw, "height": ch, "axis": axis}, "shots": len(cuts) + 1,
            "keyframes": [{"t": round(float(t), 2), axis: int(v)} for t, v in list(zip(times, pos))[:: max(1, len(pos) // 12)]],
            "camera_travel": round(moves, 2)}
