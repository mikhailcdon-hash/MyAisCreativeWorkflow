"""Colour LUTs: bake image colour operations into a .cube file, learn a LUT from a before/after pair,
match one shot's colours to a reference (image or video), and apply image colour ops to video."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from pydantic import Field

from . import image_ops as I
from . import video_ops as V
from .core import MediaError, kind_of

Resolver = Callable[[str], Path]
TmpMaker = Callable[[str], Path]


# ------------------------------------------------------------------ basics

def identity_grid(n: int) -> np.ndarray:
    """[b][g][r] -> (r, g, b) in 0..1, the layout .cube files use."""
    v = np.linspace(0.0, 1.0, n, dtype=np.float32)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def write_cube(lut: np.ndarray, path: Path, title: str = "ai-media-toolkit") -> Path:
    n = lut.shape[0]
    flat = np.clip(lut, 0, 1).reshape(-1, 3)  # C order of [b][g][r]: red changes fastest, as .cube wants
    lines = [f'TITLE "{title[:60]}"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in flat]
    path.write_text("\n".join(lines) + "\n")
    return path


def blend_with_identity(lut: np.ndarray, strength: float) -> np.ndarray:
    s = max(0.0, min(1.0, strength))
    return identity_grid(lut.shape[0]) * (1 - s) + lut * s


def _check_size(n: int) -> int:
    if not 2 <= n <= 65:
        raise MediaError("LUT size must be between 2 and 65 (17, 33 and 65 are the usual sizes).")
    return n


# ------------------------------------------------------------------ bake image ops

def _run_ops(im: Image.Image, ops: list[dict[str, Any]], resolve: Resolver) -> np.ndarray:
    for op in ops:
        im = I.apply_op(im, op, resolve)
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def lut_from_ops(ops: list[dict[str, Any]], resolve: Resolver, size: int = 33) -> np.ndarray:
    """Run image operations on every colour of an identity grid. Only per-pixel colour ops can become a LUT,
    so the ops are also run on a shuffled copy: if the shuffle changes the answer, the op depends on where a
    pixel is or on its neighbours (blur, vignette, crop...) and cannot be a LUT."""
    n = _check_size(size)
    if not ops:
        raise MediaError("Give at least one colour operation to bake into the LUT.")
    grid = identity_grid(n).reshape(n * n, n, 3)
    px = (np.round(grid * 255)).astype(np.uint8)
    base = Image.fromarray(px, "RGB")
    out = _run_ops(base, ops, resolve)
    if out.shape != grid.shape:
        raise MediaError("These operations change the picture's size, so they can't be baked into a colour LUT. "
                         "Use only colour operations (adjust, curves, filter, hsl, split_tone, levels...).")
    rng = np.random.default_rng(7)
    perm = rng.permutation(n * n * n)
    shuffled = Image.fromarray(px.reshape(-1, 3)[perm].reshape(px.shape), "RGB")
    out2 = _run_ops(shuffled, ops, resolve).reshape(-1, 3)
    expect = out.reshape(-1, 3)[perm]
    if float(np.abs(out2 - expect).max()) > 3 / 255:
        names = ", ".join(str(o.get("op")) for o in ops)
        raise MediaError(f"Some of these operations ({names}) look at a pixel's position or its neighbours "
                         "(like blur, vignette, grain or sharpen), so they can't become a colour LUT. "
                         "Keep only colour operations in the list.")
    # undo the 8-bit rounding of the input grid so the LUT maps exact grid colours
    return out.reshape(n, n, n, 3)


# ------------------------------------------------------------------ learn from a before/after pair

def lut_from_example(before: np.ndarray, after: np.ndarray, size: int = 33) -> np.ndarray:
    """Learn the colour change between two versions of the same picture (same framing). Colours the pair
    never shows are filled from nearby learned colours, so the LUT stays smooth."""
    n = _check_size(size)
    if before.shape != after.shape:
        raise MediaError("The before and after pictures must be the same size (the same shot, only recoloured).")
    src = before.reshape(-1, 3)
    dst = after.reshape(-1, 3)
    idx = np.clip(np.rint(src * (n - 1)).astype(int), 0, n - 1)
    flat = idx[:, 2] * n * n + idx[:, 1] * n + idx[:, 0]
    count = np.bincount(flat, minlength=n**3).astype(np.float32)
    offset = np.zeros((n**3, 3), np.float32)
    for c in range(3):
        offset[:, c] = np.bincount(flat, weights=dst[:, c] - src[:, c], minlength=n**3)
    known = count > 0
    if known.sum() < 8:
        raise MediaError("The pictures have too few different colours to learn a LUT from.")
    offset[known] /= count[known, None]
    off = offset.reshape(n, n, n, 3)
    weight = known.reshape(n, n, n).astype(np.float32)
    # fill unknown cells by repeated neighbour averaging (known cells stay fixed)
    fixed = weight > 0
    w = weight.copy()
    for _ in range(4 * n):
        acc = np.zeros_like(off)
        wacc = np.zeros_like(w)
        for axis in range(3):
            for shift in (-1, 1):
                acc += np.roll(off * w[..., None], shift, axis=axis)
                wacc += np.roll(w, shift, axis=axis)
                # stop wraparound at the cube's edges
                edge = [slice(None)] * 3
                edge[axis] = 0 if shift == 1 else -1
                acc[tuple(edge)] -= np.roll(off * w[..., None], shift, axis=axis)[tuple(edge)]
                wacc[tuple(edge)] -= np.roll(w, shift, axis=axis)[tuple(edge)]
        has = wacc > 0
        new = np.where(has[..., None], acc / np.maximum(wacc, 1e-6)[..., None], 0)
        off = np.where(fixed[..., None], off, new)
        w = np.where(fixed, 1.0, has.astype(np.float32))
        if w.min() > 0:
            break
    return np.clip(identity_grid(n) + off, 0, 1)


# ------------------------------------------------------------------ colour match

def sample_pixels(path: Path, tmp: TmpMaker, frames: int = 12) -> np.ndarray:
    """Pixels (N x 3, 0..1) from a photo, or from frames spread through a video."""
    kind = kind_of(path)
    if kind == "image":
        with I.load_image(path) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384))
            return np.asarray(im, np.float32).reshape(-1, 3) / 255.0
    if kind == "video":
        d = tmp("")
        d.mkdir(parents=True, exist_ok=True)
        files = V.extract_frames(path, d, count=frames, fmt="png", width=240)
        if not files:
            raise MediaError(f"Couldn't read any frames from {path.name}.")
        arrs = []
        for f in files:
            with Image.open(f) as im:
                arrs.append(np.asarray(im.convert("RGB"), np.float32).reshape(-1, 3) / 255.0)
        return np.concatenate(arrs)
    raise MediaError(f"{path.name} is not a photo or video.")


_M = np.array([[0.2126, 0.7152, 0.0722], [0.5, -0.4542, -0.0458], [-0.1146, -0.3854, 0.5]], np.float32)


def color_match_lut(src_px: np.ndarray, ref_px: np.ndarray, size: int = 33, strength: float = 0.8,
                    match_contrast: bool = True) -> np.ndarray:
    """Statistics transfer in an opponent colour space (brightness + two colour axes): the shot takes on the
    reference's average colour, tint and (optionally) contrast. Returned as a LUT so it works for video too."""
    n = _check_size(size)
    s_lab = src_px @ _M.T
    r_lab = ref_px @ _M.T
    s_mean, s_std = s_lab.mean(0), s_lab.std(0) + 1e-6
    r_mean, r_std = r_lab.mean(0), r_lab.std(0) + 1e-6
    scale = r_std / s_std
    if not match_contrast:
        scale[0] = 1.0
    scale = np.clip(scale, 0.4, 2.5)  # keep extreme references from wrecking the shot
    grid = identity_grid(n).reshape(-1, 3)
    g_lab = grid @ _M.T
    out = ((g_lab - s_mean) * scale + r_mean) @ np.linalg.inv(_M).T
    return blend_with_identity(np.clip(out, 0, 1).reshape(n, n, n, 3), strength)


# ------------------------------------------------------------------ apply

def apply_lut_to_image(src: Path, lut: np.ndarray, out: Path) -> None:
    with I.load_image(src) as im:
        im = I.to_rgba(im.copy())
    rgb, alpha = I._split_alpha(im)
    res = I._join_alpha(I.apply_lut_array(rgb, lut), alpha)
    I.save_image(res, out)


def apply_lut_to_video(src: Path, lut_path: Path, out: Path, resolve: Resolver, tmp: TmpMaker, crf: int = 18) -> None:
    key = str(lut_path)
    V.edit_video(src, out, [{"op": "lut", "path": key}], lambda s: lut_path if s == key else resolve(s), tmp, crf=crf)


# ------------------------------------------------------------------ video op: image colour ops on video

class VColorOps(I.Op):
    """Apply photo colour operations to a video, baked into a LUT: operations = list of image ops such as
    adjust, curves, hsl, split_tone, levels, channel_mixer, filter. strength 0-1."""
    operations: list[dict[str, Any]] = Field(min_length=1)
    strength: float = 1.0
    size: int = 33


def _video_color_ops(g: V.Graph, p: VColorOps, resolve: Resolver, tmp: TmpMaker) -> None:
    lut = blend_with_identity(lut_from_ops(p.operations, resolve, p.size), p.strength)
    path = write_cube(lut, tmp(".cube"))
    g.vf(f"lut3d=file='{V._esc_path(path)}'")


def _register() -> None:
    V.VIDEO_OPS["color_ops"] = VColorOps
    V.EXTRA_HANDLERS[VColorOps] = _video_color_ops


_register()

from . import colorspace  # noqa: E402,F401  (registers color_space)
