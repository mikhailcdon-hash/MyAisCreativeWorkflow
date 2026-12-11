"""Automatic selections: the main subject and the sky (like Lightroom's Select Subject / Select Sky).

Without extra downloads these work from the picture itself:
- sky: blue, overcast-white or sunset-coloured smooth areas joined to the top of the frame, plus the same colour
  showing through gaps lower down (between leaves, around buildings).
- subject: what stands out from the frame's edges (colour contrast against the border colours, weighted
  towards the middle), kept as the biggest connected shapes with holes filled.
Both are then snapped to real edges with a guided filter, so hair and branches get soft, accurate edges.

For people and busy scenes a trained neural network does much better, so the subject mask uses one by default
(see ai_models: IS-Net, U^2-Net or BiRefNet, downloaded once from the official release with a checksum).
If the model can't be had (offline, AI_MEDIA_NO_DOWNLOAD=1), it falls back to the built-in method above.
`model` can also be the path of your own salient-object ONNX file, or 'rembg' uses that package if installed.
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .core import MediaError

WORK = 320  # working size (long side) for the analysis; edges are refined at full size


# ------------------------------------------------------------------ small image helpers

def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window, edges clamped (summed-area table)."""
    if r <= 0:
        return a
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k)).astype(np.float32)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float = 1e-3) -> np.ndarray:
    """He et al. guided filter: smooths `src` while following the edges of `guide` (both HxW floats)."""
    mi, mp = _box(guide, r), _box(src, r)
    cov = _box(guide * src, r) - mi * mp
    var = _box(guide * guide, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return _box(a, r) * guide + _box(b, r)


def _resize(a: np.ndarray, size: tuple[int, int], resample=Image.BILINEAR) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize(size, resample), np.float32)


def _small(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, WORK / max(h, w))
    if s >= 1.0:
        return rgb
    size = (max(8, round(w * s)), max(8, round(h * s)))
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB").resize(size, Image.BOX)
    return np.asarray(im, np.float32) / 255


def _components(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected labels (0 = none) and each label's size (index = label)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    sizes = [0]
    ys, xs = np.nonzero(mask)
    n = 0
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        q = deque([(y0, x0)])
        cnt = 0
        while q:
            y, x = q.popleft()
            cnt += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n
                    q.append((ny, nx))
        sizes.append(cnt)
    return lab, sizes


def _otsu(v: np.ndarray) -> float:
    hist, edges = np.histogram(v, 64, (0, 1))
    hist = hist.astype(np.float64)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = hist.cumsum()
    w1 = hist.sum() - w0
    m0 = (hist * mids).cumsum() / np.maximum(w0, 1)
    m1 = ((hist * mids).sum() - (hist * mids).cumsum()) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(mids[int(np.argmax(between))])


def _refine(rgb: np.ndarray, small_mask: np.ndarray, soft: bool) -> np.ndarray:
    h, w = rgb.shape[:2]
    m = _resize(small_mask, (w, h))
    if not soft:
        return np.clip(m, 0, 1)
    guide = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)
    r = max(2, round(max(h, w) / 160))
    out = guided_filter(guide, m, r, 2e-3)
    return np.clip((out - 0.5) * 1.4 + 0.5, 0, 1).astype(np.float32)


def _texture(gray: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(gray)
    return _box(np.sqrt(gx * gx + gy * gy), 2)


# ------------------------------------------------------------------ sky

def sky_mask(rgb: np.ndarray, *, sensitivity: float = 0.5, refine: bool = True) -> np.ndarray:
    """HxW float mask of the sky. sensitivity 0-1 (higher takes in more hazy or textured sky)."""
    s = _small(rgb)
    h, w = s.shape[:2]
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    v = s.max(-1)
    mn = s.min(-1)
    sat = (v - mn) / np.maximum(v, 1e-4)
    gray = r * 0.299 + g * 0.587 + b * 0.114
    tex = _texture(gray)
    k = 0.6 + sensitivity * 1.2
    smooth = tex < 0.022 * k
    yy = np.repeat(np.linspace(0, 1, h)[:, None], w, 1)
    blue = (b > r + 0.02) & (b >= g - 0.04) & (v > 0.28)
    overcast = (v > 0.6 - 0.1 * sensitivity) & (sat < 0.22)
    warm = (v > 0.45) & (yy < 0.6) & (sat < 0.8) & (r >= g - 0.02) & (r > b + 0.04)  # sunrise / sunset skies, upper part only
    cand = smooth & (blue | overcast | warm)
    lab, sizes = _components(cand)
    top = set(np.unique(lab[: max(1, h // 40)]).tolist()) - {0}
    if not top:
        return np.zeros(rgb.shape[:2], np.float32)
    keep = np.isin(lab, sorted(top)) & (np.array(sizes)[lab] > h * w * 0.004)
    if not keep.any():
        return np.zeros(rgb.shape[:2], np.float32)
    # sky colour seen through gaps lower down (between branches, behind poles)
    mean = s[keep].mean(0)
    sd = s[keep].std(0).mean() + 0.03
    lowest = np.nonzero(keep.any(1))[0].max()
    near = (np.sqrt(((s - mean) ** 2).sum(-1)) < 2.2 * sd + 0.04 * sensitivity) & (blue | overcast | warm)
    near &= yy <= (lowest + 1) / h
    m = (keep | near).astype(np.float32)
    return _refine(rgb, m, refine)


# ------------------------------------------------------------------ subject

def _kmeans(px: np.ndarray, k: int, iters: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    c = px[rng.choice(len(px), min(k, len(px)), replace=False)]
    for _ in range(iters):
        d = ((px[:, None, :] - c[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for i in range(len(c)):
            if (a == i).any():
                c[i] = px[a == i].mean(0)
    return c


def _opponent(s: np.ndarray) -> np.ndarray:
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    return np.stack([(r + g + b) / 3, (r - g) * 0.9, ((r + g) / 2 - b) * 0.9], -1)


def _saliency(rgb: np.ndarray, refine: bool) -> np.ndarray:
    s = _small(rgb)
    h, w = s.shape[:2]
    f = _opponent(s)
    bw = max(2, round(min(h, w) * 0.04))
    border = np.concatenate([f[:bw].reshape(-1, 3), f[-bw:].reshape(-1, 3),
                             f[:, :bw].reshape(-1, 3), f[:, -bw:].reshape(-1, 3)])
    cents = _kmeans(border.astype(np.float32), 6)
    d = np.sqrt(((f[..., None, :] - cents[None, None]) ** 2).sum(-1)).min(-1)
    # texture contrast helps when subject and background share a colour
    tex = _texture(f[..., 0])
    btex = np.median(np.concatenate([tex[:bw].ravel(), tex[-bw:].ravel(), tex[:, :bw].ravel(), tex[:, -bw:].ravel()]))
    d = d + 0.5 * np.clip(tex - btex, 0, None)
    d = _box(d, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    prior = np.exp(-(((xx / w - 0.5) ** 2) + ((yy / h - 0.5) ** 2)) / (2 * 0.32 ** 2))
    sal = d * (0.45 + 0.55 * prior)
    top = float(np.percentile(sal, 99.5))
    if top < 0.05:  # nothing stands out from the edges
        return np.zeros(rgb.shape[:2], np.float32)
    sal = sal / max(top, 0.12)
    sal = np.clip(sal, 0, 1)
    fg = sal > max(0.18, _otsu(sal))
    lab, sizes = _components(fg)
    if len(sizes) <= 1:
        return np.zeros(rgb.shape[:2], np.float32)
    biggest = max(sizes[1:])
    keep = np.isin(lab, [i for i, n in enumerate(sizes) if i and n >= biggest * 0.25])
    # fill holes: background pieces that don't reach the frame edge
    blab, _ = _components(~keep)
    edge = set(np.unique(np.concatenate([blab[0], blab[-1], blab[:, 0], blab[:, -1]])).tolist())
    holes = (blab > 0) & ~np.isin(blab, sorted(edge))
    m = (keep | holes).astype(np.float32)
    return _refine(rgb, m, refine)


def _onnx_subject(rgb: np.ndarray, model: Path) -> np.ndarray:
    from . import ai_models as AI

    if not model.is_file():
        raise MediaError(f"Model file not found: {model}")
    return AI.run_matte(rgb, model)


def _looks_like_path(name: str) -> bool:
    return name.lower().endswith(".onnx") or "/" in name or "\\" in name


def subject_mask_ex(rgb: np.ndarray, *, method: str = "auto", model=None,
                    refine: bool = True) -> tuple[np.ndarray, str]:
    """Mask of the main subject and a note of what made it.
    method: auto (trained AI model, else built-in), ai (model only), saliency (built-in), rembg, model (a file).
    model: fast | standard | best, or the path of an ONNX file."""
    from . import ai_models as AI

    if method not in ("auto", "ai", "saliency", "rembg", "model"):
        raise MediaError("subject method is auto, ai, saliency, rembg or model.")
    env = os.environ.get("AI_MEDIA_SUBJECT_MODEL", "").strip()
    name = str(model) if model is not None else (env or None)
    if name is not None and (isinstance(model, Path) or _looks_like_path(name)):
        path = Path(name).expanduser()
        if method in ("auto", "ai", "model"):
            return _onnx_subject(rgb, path), f"model file {path.name}"
    elif method == "model":
        raise MediaError("method 'model' needs model: the path of a salient-object ONNX file "
                         "(or use method 'ai' with model fast, standard or best).")
    if method == "rembg":
        try:
            from rembg import remove  # type: ignore
        except ImportError:
            raise MediaError("rembg is not installed; use method 'ai' (built in) or 'saliency'.") from None
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
        return np.asarray(remove(im).getchannel("A"), np.float32) / 255, "rembg"
    if method in ("auto", "ai"):
        want = name if name is not None else AI.best_available()
        if method == "ai" and want is None:
            want = AI.DEFAULT
        if want is not None:
            try:
                s = AI.spec(want)
                m = AI.subject(rgb, s.name)
                h, w = rgb.shape[:2]
                if refine and max(h, w) > s.side * 1.5:  # snap an upscaled matte to the real edges
                    guide = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)
                    m = np.clip(guided_filter(guide, m, max(2, round(max(h, w) / 400)), 1e-3), 0, 1)
                return m.astype(np.float32), f"AI model ({s.name})"
            except MediaError as e:
                if method == "ai":
                    raise
                return _saliency(rgb, refine), f"built-in (AI model unavailable: {e})"
    return _saliency(rgb, refine), "built-in"


def subject_mask(rgb: np.ndarray, *, method: str = "auto", model=None, refine: bool = True) -> np.ndarray:
    """HxW float mask of the main subject (see subject_mask_ex)."""
    return subject_mask_ex(rgb, method=method, model=model, refine=refine)[0]


def describe_mask(m: np.ndarray) -> dict:
    sel = m > 0.5
    share = float(sel.mean() * 100)
    info = {"selected_percent": round(share, 1)}
    if sel.any():
        ys, xs = np.nonzero(sel)
        h, w = m.shape
        info["box"] = {"x": int(xs.min()), "y": int(ys.min()), "width": int(xs.max() - xs.min() + 1),
                       "height": int(ys.max() - ys.min() + 1)}
        info["centre_percent"] = [round(float(xs.mean()) / w * 100, 1), round(float(ys.mean()) / h * 100, 1)]
    return info


__all__ = ["sky_mask", "subject_mask", "subject_mask_ex", "guided_filter", "describe_mask", "math"]
