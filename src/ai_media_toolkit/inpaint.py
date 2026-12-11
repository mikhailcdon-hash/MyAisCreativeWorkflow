"""Content-aware fill: remove objects and fill the hole with texture copied from the rest of the picture,
like Photoshop's Content-Aware Fill (not generative AI: it rebuilds from what's already in the frame).

Method: multi-scale PatchMatch (Barnes et al. 2009) with expectation-maximisation voting (Wexler et al. 2007),
vectorised in numpy. It works coarse-to-fine, so large holes get a sensible overall layout first and fine
texture last.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from .core import MediaError

PATCH = 7
R = PATCH // 2
SAMPLE = (-3, -1, 0, 1, 3)  # patch pixels compared during the search (a sparse 5x5 grid of the 7x7 patch)


def _resize_rgb(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    chans = [np.asarray(Image.fromarray(a[..., c].astype(np.float32), "F").resize(size, Image.BILINEAR), np.float32)
             for c in range(a.shape[2])]
    return np.stack(chans, -1)


def _resize_mask(m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.BOX)) > 0


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for _ in range(r):
        o = out.copy()
        o[1:] |= out[:-1]
        o[:-1] |= out[1:]
        o[:, 1:] |= out[:, :-1]
        o[:, :-1] |= out[:, 1:]
        out = o
    return out


def _patch_dist(img: np.ndarray, ty: np.ndarray, tx: np.ndarray, sy: np.ndarray, sx: np.ndarray,
                tw: np.ndarray) -> np.ndarray:
    """Weighted SSD between target patches at (ty,tx) and source patches at (sy,sx). tw = HxW known-weight."""
    d = np.zeros(len(ty), np.float32)
    wsum = np.zeros(len(ty), np.float32)
    for dy in SAMPLE:
        for dx in SAMPLE:
            w = tw[ty + dy, tx + dx]
            diff = img[ty + dy, tx + dx] - img[sy + dy, sx + dx]
            d += w * (diff * diff).sum(-1)
            wsum += w
    return d / np.maximum(wsum, 1e-3)


def _random_valid(n: int, vy: np.ndarray, vx: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    i = rng.integers(0, len(vy), n)
    return vy[i], vx[i]


def _scale_pass(img: np.ndarray, hole: np.ndarray, nny: np.ndarray | None, nnx: np.ndarray | None,
                rng, em_iters: int, pm_iters: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = hole.shape
    # source centres: whole patch inside the picture and away from the hole
    bad = _dilate(hole, R)
    valid = ~bad
    valid[:R] = valid[-R:] = False
    valid[:, :R] = valid[:, -R:] = False
    vy, vx = np.nonzero(valid)
    if len(vy) == 0:
        raise MediaError("The area to fill covers almost the whole picture, so there's nothing left to copy from.")
    # target centres: patches that touch the hole
    tgt = _dilate(hole, R)
    tgt[:R] = tgt[-R:] = False
    tgt[:, :R] = tgt[:, -R:] = False
    # keep hole pixels near the border fillable: clamp them onto valid centres via the vote step
    ty, tx = np.nonzero(tgt)
    if nny is None:
        sy, sx = _random_valid(len(ty), vy, vx, rng)
    else:
        sy, sx = nny[ty, tx], nnx[ty, tx]
        ok = valid[np.clip(sy, 0, H - 1), np.clip(sx, 0, W - 1)]
        ry, rx = _random_valid(int((~ok).sum()), vy, vx, rng)
        sy, sx = sy.copy(), sx.copy()
        sy[~ok], sx[~ok] = ry, rx
    idx = -np.ones((H, W), np.int64)
    idx[ty, tx] = np.arange(len(ty))
    for _ in range(em_iters):
        known_w = np.where(hole, 0.25, 1.0).astype(np.float32)  # filled guesses count less than real pixels
        dist = _patch_dist(img, ty, tx, sy, sx, known_w)
        for it in range(pm_iters):
            # propagation (jump flooding over neighbours in the target set)
            for step in (8, 4, 2, 1):
                for oy, ox in ((step, 0), (-step, 0), (0, step), (0, -step)):
                    ny, nx = ty + oy, tx + ox
                    inb = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                    j = np.full(len(ty), -1, np.int64)
                    j[inb] = idx[ny[inb], nx[inb]]
                    has = j >= 0
                    if not has.any():
                        continue
                    cy = sy.copy()
                    cx = sx.copy()
                    cy[has] = sy[j[has]] - oy
                    cx[has] = sx[j[has]] - ox
                    cy = np.clip(cy, 0, H - 1)
                    cx = np.clip(cx, 0, W - 1)
                    cand = has & valid[cy, cx]
                    if cand.any():
                        c = np.nonzero(cand)[0]
                        dc = _patch_dist(img, ty[c], tx[c], cy[c], cx[c], known_w)
                        better = dc < dist[c]
                        b = c[better]
                        sy[b], sx[b], dist[b] = cy[b], cx[b], dc[better]
            # random search around the current match, plus a few anywhere
            rad = max(H, W)
            while rad >= 1:
                cy = np.clip(sy + rng.integers(-rad, rad + 1, len(sy)), 0, H - 1)
                cx = np.clip(sx + rng.integers(-rad, rad + 1, len(sx)), 0, W - 1)
                cand = valid[cy, cx]
                c = np.nonzero(cand)[0]
                if len(c):
                    dc = _patch_dist(img, ty[c], tx[c], cy[c], cx[c], known_w)
                    better = dc < dist[c]
                    b = c[better]
                    sy[b], sx[b], dist[b] = cy[b], cx[b], dc[better]
                rad //= 2
            if it == 0:
                ry, rx = _random_valid(len(ty), vy, vx, rng)
                dc = _patch_dist(img, ty, tx, ry, rx, known_w)
                better = dc < dist
                sy[better], sx[better], dist[better] = ry[better], rx[better], dc[better]
        # vote: every hole pixel = weighted average of what overlapping patches say it should be
        n = H * W
        acc = np.zeros((n, img.shape[2]), np.float64)
        wacc = np.zeros(n, np.float64)
        sigma2 = max(1e-4, float(np.percentile(dist, 75)))
        wt = np.exp(-dist / (2 * sigma2))
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                q = (ty + dy) * W + (tx + dx)
                vals = img[sy + dy, sx + dx] * wt[:, None]
                for c in range(img.shape[2]):
                    acc[:, c] += np.bincount(q, vals[:, c], n)
                wacc += np.bincount(q, wt, n)
        acc = acc.reshape(H, W, -1)
        wacc = wacc.reshape(H, W)
        fill = hole & (wacc > 0)
        img = img.copy()
        img[fill] = (acc[fill] / wacc[fill][:, None]).astype(np.float32)
    nny = np.zeros((H, W), np.int64)
    nnx = np.zeros((H, W), np.int64)
    nny[ty, tx], nnx[ty, tx] = sy, sx
    return img, nny, nnx


def _diffuse(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    out = img.copy()
    known = ~hole
    if known.any():
        out[hole] = img[known].mean(0)
    for _ in range(60):
        avg = (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4
        out[hole] = avg[hole]
    return out


def fill_region(rgb: np.ndarray, hole: np.ndarray, *, seed: int = 0, quality: str = "normal",
                context: float = 1.5) -> np.ndarray:
    """rgb HxWx3 float 0-1, hole HxW bool. Returns rgb with the hole rebuilt from the rest of the picture.
    context: how far around the hole (in hole sizes) to look for material."""
    if not hole.any():
        return rgb
    H, W = hole.shape
    ys, xs = np.nonzero(hole)
    hh, hw = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
    pad = int(max(hh, hw) * context) + 3 * PATCH
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    crop = rgb[y0:y1, x0:x1].astype(np.float32)
    cm = hole[y0:y1, x0:x1]
    if cm.mean() > 0.85:
        raise MediaError("The area to fill covers almost the whole picture, so there's nothing left to copy from.")
    rng = np.random.default_rng(seed)
    ch, cw = cm.shape
    # pyramid: coarsest level puts the hole at about 10 px across
    levels = 0
    while max(hh, hw) / (2 ** levels) > 10 and min(ch, cw) / (2 ** (levels + 1)) > 3 * PATCH:
        levels += 1
    em, pm = {"fast": (2, 1), "normal": (4, 2), "best": (6, 3)}.get(quality, (4, 2))
    nny = nnx = None
    img = None
    for lv in range(levels, -1, -1):
        f = 2 ** lv
        size = (max(PATCH * 2 + 1, round(cw / f)), max(PATCH * 2 + 1, round(ch / f)))
        base = _resize_rgb(crop, size) if f > 1 else crop.copy()
        hm = _resize_mask(cm, size) if f > 1 else cm.copy()
        if img is None:
            cur = _diffuse(base, hm)
        else:
            up = _resize_rgb(img, size)
            cur = base.copy()
            cur[hm] = up[hm]
            if nny is not None:
                sh, sw = hm.shape
                ry = np.clip(np.arange(sh) * nny.shape[0] // sh, 0, nny.shape[0] - 1)
                rx = np.clip(np.arange(sw) * nny.shape[1] // sw, 0, nny.shape[1] - 1)
                ny_up = nny[np.ix_(ry, rx)] * sh / nny.shape[0] + (np.arange(sh) % 2)[:, None]
                nx_up = nnx[np.ix_(ry, rx)] * sw / nnx.shape[1] + (np.arange(sw) % 2)[None, :]
                nny, nnx = ny_up.astype(np.int64), nx_up.astype(np.int64)
        img, nny, nnx = _scale_pass(cur, hm, nny, nnx, rng, em if lv else max(2, em - 1), pm)
    out = rgb.astype(np.float32).copy()
    region = out[y0:y1, x0:x1]
    region[cm] = img[cm]
    return out


# ------------------------------------------------------------------ image op

from typing import Any, Literal, Optional, Union  # noqa: E402

from pydantic import Field  # noqa: E402

from . import image_extra as IX  # noqa: E402
from . import image_ops as I  # noqa: E402


class ContentAwareFill(I.Op):
    """Remove an object and rebuild the area from the rest of the picture (like Photoshop's Content-Aware
    Fill; it copies real texture such as grass, brick, sky or water, it doesn't invent new things).
    Say what to remove with regions (boxes or circles, like heal) and/or mask (any selection: subject, colour,
    image mask...). grow (px) widens the area to catch edges and shadows. quality fast, normal or best.
    context: how far around the hole to borrow from, in hole sizes (1.5 default). seed changes the result.
    model: path to an AI inpainting model in ONNX form (LaMa or MI-GAN style: image + mask in, picture out),
    which can invent what was behind the object instead of copying texture; the AI_MEDIA_INPAINT_MODEL setting
    makes one the default. Without one, the built-in texture fill is used."""
    regions: Optional[list[IX.Region]] = None
    mask: Optional[Union[IX.Mask, list[IX.Mask]]] = None
    grow: int = Field(4, ge=0, le=100)
    quality: Literal["fast", "normal", "best"] = "normal"
    context: float = Field(1.5, ge=0.5, le=6)
    seed: int = 0
    model: Optional[str] = None


def content_aware_fill(im: Image.Image, p: ContentAwareFill, resolve) -> Image.Image:
    im = I.to_rgba(im)
    if not p.regions and p.mask is None:
        raise MediaError("content_aware_fill needs regions (boxes or circles) or a mask of what to remove.")
    hole = np.zeros((im.height, im.width), bool)
    if p.regions:
        hole |= np.asarray(IX._regions_mask(im, p.regions, 0), np.uint8) > 127
    if p.mask is not None:
        hole |= IX.combine_masks(im, p.mask, resolve) > 0.5
    if p.grow:
        hole = _dilate(hole, p.grow)
    if not hole.any():
        return im
    arr = np.asarray(im, np.float32) / 255
    model = p.model or os.environ.get("AI_MEDIA_INPAINT_MODEL")
    if model:
        from . import ai_models as AI

        path = Path(model).expanduser()
        if not path.is_absolute() and resolve is not None:
            path = resolve(model)
        if not path.exists():
            raise MediaError(f"The inpainting model {model} wasn't found.")
        out = AI.run_inpaint(arr[..., :3], hole, path)
    else:
        out = fill_region(arr[..., :3], hole, seed=p.seed, quality=p.quality, context=p.context)
    res = np.concatenate([out, arr[..., 3:]], -1)
    return Image.fromarray(np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8), "RGBA")


I._reg("content_aware_fill", ContentAwareFill, content_aware_fill, True)
