"""Point/box tracking (like After Effects' tracker or Resolve's window tracker), done locally with numpy.

A box drawn on one frame is followed through the clip by normalised cross-correlation on a small greyscale
copy of each frame. The template slowly adapts so gradual changes in look don't lose the target, and the
result reports a confidence per frame so callers know when the track got shaky.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .core import MediaError, _need, find_tools, probe

WORK_WIDTH = 480  # frames are tracked at this width; positions are scaled back to full size


def read_frames(src: Path, width: int, height: int, *, start: float = 0.0, end: Optional[float] = None,
                fps: Optional[float] = None, gray: bool = False, scale_width: Optional[int] = None
                ) -> Iterator[np.ndarray]:
    """Yield decoded frames (uint8 HxWx3, or HxW when gray) from ffmpeg, upright and at a constant rate."""
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    w, h = width, height
    vf = []
    if scale_width and scale_width < width:
        w = scale_width - scale_width % 2
        h = max(2, int(round(height * w / width / 2)) * 2)
        vf.append(f"scale={w}:{h}:flags=area")
    if fps:
        vf.append(f"fps={fps}")
    cmd = [exe, "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - start):.3f}"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    pix = "gray" if gray else "rgb24"
    cmd += ["-an", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    ch = 1 if gray else 3
    size = w * h * ch
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 2)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            arr = np.frombuffer(buf, np.uint8)
            yield arr.reshape(h, w) if gray else arr.reshape(h, w, 3)
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.kill()
        proc.wait()


def _ncc_map(area: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of tpl at every valid position in area (FFT + running sums)."""
    th, tw = tpl.shape
    ah, aw = area.shape
    t = tpl - tpl.mean()
    tn = np.sqrt((t * t).sum()) + 1e-6
    fh, fw = ah + th - 1, aw + tw - 1
    num = np.fft.irfft2(np.fft.rfft2(area, (fh, fw)) * np.fft.rfft2(t[::-1, ::-1], (fh, fw)), (fh, fw))
    num = num[th - 1:ah, tw - 1:aw]
    n = th * tw
    c1 = np.pad(area, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    c2 = np.pad(area * area, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s1 = c1[th:, tw:] - c1[:-th, tw:] - c1[th:, :-tw] + c1[:-th, :-tw]
    s2 = c2[th:, tw:] - c2[:-th, tw:] - c2[th:, :-tw] + c2[:-th, :-tw]
    var = np.maximum(s2 - s1 * s1 / n, 0)
    return num / (np.sqrt(var) * tn + 1e-6)


def _ncc_search(img: np.ndarray, tpl: np.ndarray, cx: float, cy: float, radius: int) -> tuple[float, float, float]:
    """Best match of tpl in img near (cx, cy). Returns (cx, cy, score in -1..1)."""
    th, tw = tpl.shape
    H, W = img.shape
    x0 = int(round(cx - tw / 2 - radius))
    y0 = int(round(cy - th / 2 - radius))
    x0c, y0c = max(0, x0), max(0, y0)
    x1c = min(W, x0 + tw + 2 * radius)
    y1c = min(H, y0 + th + 2 * radius)
    area = img[y0c:y1c, x0c:x1c].astype(np.float64)
    if area.shape[0] < th or area.shape[1] < tw:
        return cx, cy, 0.0
    score = _ncc_map(area, tpl)
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[iy, ix])
    # sub-pixel refinement with a parabola through the neighbours
    dx = dy = 0.0
    if 0 < ix < score.shape[1] - 1:
        a, b, c = score[iy, ix - 1], score[iy, ix], score[iy, ix + 1]
        den2 = a - 2 * b + c
        dx = 0.5 * (a - c) / den2 if abs(den2) > 1e-9 else 0.0
    if 0 < iy < score.shape[0] - 1:
        a, b, c = score[iy - 1, ix], score[iy, ix], score[iy + 1, ix]
        den2 = a - 2 * b + c
        dy = 0.5 * (a - c) / den2 if abs(den2) > 1e-9 else 0.0
    return x0c + ix + dx + tw / 2, y0c + iy + dy + th / 2, best


def track_box(src: Path, box: tuple[float, float, float, float], *, start: float = 0.0, end: Optional[float] = None,
              fps: Optional[float] = None, adapt: float = 0.08) -> dict[str, Any]:
    """Follow the content of box (x, y, w, h in full-size pixels, on the first frame at `start`).
    Returns per-frame centres in full-size pixels, the box size, and confidence."""
    info = probe(src)
    W, H = int(info.get("width") or 0), int(info.get("height") or 0)
    if not W or not H:
        raise MediaError(f"{src.name} has no picture to track.")
    rate = float(fps or info.get("fps") or 30)
    bx, by, bw, bh = box
    if bw < 4 or bh < 4:
        raise MediaError("The box to track is too small; give at least 4x4 pixels.")
    if bx < 0 or by < 0 or bx + bw > W + 1 or by + bh > H + 1:
        raise MediaError(f"The box {box} goes outside the {W}x{H} frame.")
    s = min(1.0, WORK_WIDTH / W)
    # keep the template small enough to search quickly
    s_tpl = min(s, 64 / max(bw, bh)) if max(bw, bh) * s > 64 else s
    work_w = max(32, int(round(W * s_tpl / 2)) * 2)
    k = work_w / W
    tw, th = max(4, int(round(bw * k))), max(4, int(round(bh * k)))
    radius = max(6, int(round(max(tw, th) * 0.75)))
    centres: list[tuple[float, float]] = []
    conf: list[float] = []
    tpl = None
    cx, cy = (bx + bw / 2) * k, (by + bh / 2) * k
    for frame in read_frames(src, W, H, start=start, end=end, fps=rate, gray=True, scale_width=work_w):
        img = frame.astype(np.float32)
        if tpl is None:
            x0 = int(round(cx - tw / 2))
            y0 = int(round(cy - th / 2))
            x0 = min(max(0, x0), img.shape[1] - tw)
            y0 = min(max(0, y0), img.shape[0] - th)
            tpl = img[y0:y0 + th, x0:x0 + tw].copy()
            ref = tpl.copy()
            if tpl.std() < 2:
                raise MediaError("The box covers a flat area with nothing to follow; put it on a detailed part "
                                 "of the subject (edges, text, a face).")
            centres.append((cx, cy))
            conf.append(1.0)
            continue
        ncx, ncy, score = _ncc_search(img, tpl, cx, cy, radius)
        if score < 0.35:  # lost: widen the search once
            ncx2, ncy2, score2 = _ncc_search(img, ref, cx, cy, radius * 3)
            if score2 > score:
                ncx, ncy, score = ncx2, ncy2, score2
        if score >= 0.35:
            cx, cy = ncx, ncy
            x0 = int(round(cx - tw / 2))
            y0 = int(round(cy - th / 2))
            if 0 <= x0 <= img.shape[1] - tw and 0 <= y0 <= img.shape[0] - th:
                tpl = (1 - adapt) * tpl + adapt * img[y0:y0 + th, x0:x0 + tw]
        centres.append((cx, cy))
        conf.append(max(0.0, score))
    if not centres:
        raise MediaError(f"Couldn't read frames from {src.name} in that range.")
    full = [(x / k, y / k) for x, y in centres]
    return {"fps": rate, "width": W, "height": H, "box_size": (bw, bh), "centres": full, "confidence": conf,
            "start": start}


def track_summary(tr: dict[str, Any], every: float = 0.1) -> dict[str, Any]:
    """Compact keyframes (x, y = box top-left; cx, cy = centre) about every `every` seconds."""
    rate = tr["fps"]
    step = max(1, int(round(every * rate)))
    bw, bh = tr["box_size"]
    keys = []
    n = len(tr["centres"])
    for i in list(range(0, n, step)) + ([n - 1] if (n - 1) % step else []):
        cx, cy = tr["centres"][i]
        keys.append({"t": round(i / rate, 3), "cx": round(float(cx), 1), "cy": round(float(cy), 1),
                     "x": round(float(cx - bw / 2), 1), "y": round(float(cy - bh / 2), 1),
                     "confidence": round(float(tr["confidence"][i]), 2)})
    low = [k["t"] for k in keys if k["confidence"] < 0.5]
    dx = tr["centres"][-1][0] - tr["centres"][0][0]
    dy = tr["centres"][-1][1] - tr["centres"][0][1]
    return {"frames": n, "box_width": bw, "box_height": bh, "keyframes": keys,
            "moved": {"x": round(float(dx), 1), "y": round(float(dy), 1)},
            "shaky_at": low[:20], "average_confidence": round(float(np.mean(tr["confidence"])), 3)}
