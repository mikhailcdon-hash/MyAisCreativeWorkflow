"""More photo operations: masks and selective edits, HSL, grading, geometry, retouching, effects.

Every op here is registered into image_ops.IMAGE_OPS, so it works in image_edit, image_batch and
anywhere else a photo pipeline is accepted.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from .core import MediaError, parse_color
from . import image_ops as I
from .image_ops import ANCHORS, Color, Op, _join_alpha, _luma, _split_alpha, to_rgba

Length = Union[int, float, str]  # pixels, or "50%" of the image size


def _len(v: Length | None, total: int, default: float = 0) -> float:
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip()
        try:
            return float(s[:-1]) / 100 * total if s.endswith("%") else float(s)
        except ValueError:
            raise MediaError(f"Bad length {v!r}: use pixels (120) or a percentage ('25%')") from None
    return float(v)


# ---------------------------------------------------------------- masks

class Mask(BaseModel):
    """A selection. kind:
    rect / ellipse: x, y, width, height (px or '%');
    linear: gradient selection along angle (deg, 0 = left->right) from start to end (0-1);
    radial: centre cx, cy and radius (px or '%' of the shorter side), soft from inner (0-1 of radius);
    luminance: pixels with brightness between low and high (0-1);
    color: pixels near color within tolerance (0-1);
    alpha: the image's own transparency (the subject of a cutout);
    image: a greyscale mask file (white = selected);
    subject: the main subject, found automatically (like Photoshop's Select Subject). method auto (trained AI
      model, downloaded once; built-in colour/edge method if it can't be had), ai (AI only), saliency (built-in),
      rembg, or model. model: fast | standard (default) | best, or the path of your own salient-object .onnx;
    sky: the sky, found automatically (blue, overcast or sunset), including gaps between branches.
      sensitivity 0-1 takes in more hazy sky. refine (default true) snaps subject and sky edges to the photo.
    feather (px) softens the edge; invert flips it."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["rect", "ellipse", "linear", "radial", "luminance", "color", "alpha", "image", "subject", "sky"]
    x: Length = 0
    y: Length = 0
    width: Optional[Length] = None
    height: Optional[Length] = None
    angle: float = 0
    start: float = 0.0
    end: float = 1.0
    cx: Length = "50%"
    cy: Length = "50%"
    radius: Length = "40%"
    inner: float = 0.5
    low: float = 0.0
    high: float = 1.0
    softness: float = 0.1
    color: Color = None
    tolerance: float = 0.2
    path: Optional[str] = None
    method: Literal["auto", "ai", "saliency", "rembg", "model"] = "auto"
    model: Optional[str] = None
    sensitivity: float = Field(0.5, ge=0, le=1)
    refine: bool = True
    feather: float = 0
    invert: bool = False


def build_mask(im: Image.Image, m: Mask, resolve: Callable[[str], Path] | None = None) -> np.ndarray:
    """Return a float mask HxW in 0..1."""
    W, H = im.size
    k = m.kind
    if k in ("rect", "ellipse"):
        x, y = _len(m.x, W), _len(m.y, H)
        w, h = _len(m.width, W, W - x), _len(m.height, H, H - y)
        L = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(L)
        box = (x, y, x + w - 1, y + h - 1)
        (d.rectangle if k == "rect" else d.ellipse)(box, fill=255)
        arr = np.asarray(L, np.float32) / 255
    elif k == "linear":
        a = math.radians(m.angle)
        xs, ys = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
        t = (xs - 0.5) * math.cos(a) + (ys - 0.5) * math.sin(a)
        span = abs(math.cos(a)) * 0.5 + abs(math.sin(a)) * 0.5
        t = (t + span) / (2 * span)
        lo, hi = min(m.start, m.end), max(m.start, m.end)
        arr = np.clip((t - lo) / max(1e-6, hi - lo), 0, 1)
        if m.start > m.end:
            arr = 1 - arr
    elif k == "radial":
        cx, cy = _len(m.cx, W), _len(m.cy, H)
        r = max(1.0, _len(m.radius, min(W, H)))
        xs, ys = np.meshgrid(np.arange(W), np.arange(H))
        dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / r
        inner = max(0.0, min(0.999, m.inner))
        arr = np.clip((1 - dist) / max(1e-6, 1 - inner), 0, 1)
    elif k == "luminance":
        rgb, _ = _split_alpha(im)
        L = _luma(rgb)[..., 0]
        s = max(1e-3, m.softness)
        arr = np.clip((L - m.low) / s + 1, 0, 1) * np.clip((m.high - L) / s + 1, 0, 1)
    elif k == "color":
        if m.color is None:
            raise MediaError("color mask needs 'color'")
        rgb, _ = _split_alpha(im)
        c = np.array(parse_color(m.color)[:3], np.float32) / 255
        d = np.sqrt(((rgb - c) ** 2).sum(-1)) / math.sqrt(3)
        s = max(1e-3, m.softness)
        arr = np.clip((m.tolerance + s - d) / s, 0, 1)
    elif k == "alpha":
        arr = np.asarray(to_rgba(im).getchannel("A"), np.float32) / 255
    elif k in ("subject", "sky"):
        from . import smart_masks as SM

        rgb = np.asarray(im.convert("RGB"), np.float32) / 255
        if k == "sky":
            arr = SM.sky_mask(rgb, sensitivity=m.sensitivity, refine=m.refine)
        else:
            model = None
            if m.model:
                from .smart_masks import _looks_like_path

                if not _looks_like_path(m.model):
                    model = m.model
                else:
                    model = resolve(m.model) if resolve is not None else Path(m.model).expanduser()
            arr = SM.subject_mask(rgb, method=m.method, model=model, refine=m.refine)
    else:  # image
        if not m.path or resolve is None:
            raise MediaError("image mask needs 'path'")
        with I.load_image(resolve(m.path)) as src:
            mi = src.convert("L").resize((W, H), Image.LANCZOS)
        arr = np.asarray(mi, np.float32) / 255
    if m.feather > 0:
        Lm = Image.fromarray((arr * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(m.feather))
        arr = np.asarray(Lm, np.float32) / 255
    if m.invert:
        arr = 1 - arr
    return arr.astype(np.float32)


def combine_masks(im: Image.Image, masks: Union[Mask, list[Mask]], resolve=None) -> np.ndarray:
    ms = masks if isinstance(masks, list) else [masks]
    if not ms:
        raise MediaError("Give at least one mask")
    out = np.zeros((im.height, im.width), np.float32)
    for m in ms:
        out = np.maximum(out, build_mask(im, m, resolve))
    return out


def blend_with_mask(base: Image.Image, edited: Image.Image, mask: np.ndarray, opacity: float = 1.0) -> Image.Image:
    b = np.asarray(to_rgba(base), np.float32)
    e = np.asarray(to_rgba(edited).resize(base.size), np.float32)
    m = (np.clip(mask, 0, 1) * max(0.0, min(1.0, opacity)))[..., None]
    return Image.fromarray(np.clip(b * (1 - m) + e * m + 0.5, 0, 255).astype(np.uint8), "RGBA")


class Selective(Op):
    """Apply a sub-pipeline of operations only inside a selection (like a Photoshop layer mask).
    mask: one mask or a list (combined). operations: normal ops list, e.g.
    {"op":"selective","mask":{"kind":"radial","cx":"50%","cy":"40%","radius":"30%"},
     "operations":[{"op":"adjust","exposure":0.5}]}"""
    mask: Union[Mask, list[Mask]]
    operations: list[dict[str, Any]]
    opacity: float = 1.0


def selective(im: Image.Image, p: Selective, resolve) -> Image.Image:
    mask = combine_masks(im, p.mask, resolve)
    edited = to_rgba(im)
    for op in p.operations:
        if op.get("op") in ("crop", "resize", "rotate", "pad", "trim", "perspective", "smart_crop", "fit_blur"):
            raise MediaError(f"'{op.get('op')}' changes the image size, so it can't be used inside selective")
        edited = I.apply_op(edited, op, resolve)
    return blend_with_mask(im, edited, mask, p.opacity)


class MaskToAlpha(Op):
    """Use a selection as the image's transparency (keep only the selected part), e.g. an oval cut-out."""
    mask: Union[Mask, list[Mask]]


def mask_to_alpha(im: Image.Image, p: MaskToAlpha, resolve) -> Image.Image:
    m = combine_masks(im, p.mask, resolve)
    rgb, a = _split_alpha(im)
    return _join_alpha(rgb, a * m[..., None])


# ---------------------------------------------------------------- colour

HUE_BANDS = {"reds": 0, "oranges": 30, "yellows": 60, "greens": 120, "aquas": 180, "blues": 225,
             "purples": 270, "magentas": 315}


class HSLBand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hue: float = Field(0, description="degrees, -60..60")
    saturation: float = Field(0, description="-1..1")
    lightness: float = Field(0, description="-1..1")


class HSL(Op):
    """Lightroom-style HSL mixer: shift hue / saturation / lightness of one colour range at a time.
    Bands: reds, oranges, yellows, greens, aquas, blues, purples, magentas.
    e.g. {"op":"hsl","blues":{"saturation":0.4,"lightness":-0.2},"greens":{"hue":-15}}"""
    reds: Optional[HSLBand] = None
    oranges: Optional[HSLBand] = None
    yellows: Optional[HSLBand] = None
    greens: Optional[HSLBand] = None
    aquas: Optional[HSLBand] = None
    blues: Optional[HSLBand] = None
    purples: Optional[HSLBand] = None
    magentas: Optional[HSLBand] = None


def hsl(im: Image.Image, p: HSL) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    hsv = I._rgb_to_hsv(rgb)
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    dh = np.zeros_like(h)
    ds = np.zeros_like(h)
    dl = np.zeros_like(h)
    for name, centre in HUE_BANDS.items():
        band: HSLBand | None = getattr(p, name)
        if band is None:
            continue
        dist = np.abs((h - centre + 180) % 360 - 180)
        w = np.clip(1 - dist / 40, 0, 1) * np.clip(s * 3, 0, 1)
        dh += w * band.hue
        ds += w * band.saturation
        dl += w * band.lightness
    h2 = ((h + dh) % 360) / 360
    s2 = np.clip(s * (1 + ds), 0, 1)
    out = I._hsv_to_rgb(np.stack([h2, s2, v], -1))
    out = np.where(dl[..., None] >= 0, out + (1 - out) * dl[..., None] * 0.6, out * (1 + dl[..., None] * 0.6))
    return _join_alpha(out, alpha)


class SplitTone(Op):
    """Tint shadows and highlights with two colours (classic teal/orange, cross-process looks).
    balance -1 (more shadow tint) .. 1 (more highlight tint). amount 0-1."""
    shadows: Color = "#1f6f8b"
    highlights: Color = "#f4a259"
    balance: float = 0
    amount: float = 0.35


def split_tone(im: Image.Image, p: SplitTone) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    L = np.clip(_luma(rgb), 0, 1)
    pivot = 0.5 + p.balance * 0.3
    ws = np.clip((pivot - L) / pivot, 0, 1)
    wh = np.clip((L - pivot) / (1 - pivot), 0, 1)
    cs = np.array(parse_color(p.shadows)[:3], np.float32) / 255
    ch = np.array(parse_color(p.highlights)[:3], np.float32) / 255

    def soft_light(b, t):
        return np.where(t < 0.5, b - (1 - 2 * t) * b * (1 - b), b + (2 * t - 1) * (np.sqrt(np.clip(b, 0, 1)) - b))

    a = max(0.0, min(1.0, p.amount))
    out = rgb + ws * a * (soft_light(rgb, cs) - rgb) * 2 + wh * a * (soft_light(rgb, ch) - rgb) * 2
    return _join_alpha(out, alpha)


class GradientMap(Op):
    """Map brightness to a colour gradient (duotone, tritone, thermal...). colors from shadows to highlights,
    e.g. ["#1b0033", "#ff2e88", "#ffe7a3"]. strength blends with the original."""
    colors: list[Color] = Field(..., min_length=2)
    strength: float = 1.0


def gradient_map(im: Image.Image, p: GradientMap) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    L = np.clip(_luma(rgb)[..., 0], 0, 1)
    cols = np.array([parse_color(c)[:3] for c in p.colors], np.float32) / 255
    pos = np.linspace(0, 1, len(cols))
    out = np.stack([np.interp(L, pos, cols[:, i]) for i in range(3)], -1)
    s = max(0.0, min(1.0, p.strength))
    return _join_alpha(rgb * (1 - s) + out * s, alpha)


class ChannelMixer(Op):
    """Mix RGB channels: each output channel = [r,g,b] weights of the input (identity = [1,0,0] etc.).
    monochrome=true uses the red weights for a custom black & white."""
    red: list[float] = [1, 0, 0]
    green: list[float] = [0, 1, 0]
    blue: list[float] = [0, 0, 1]
    monochrome: bool = False


def channel_mixer(im: Image.Image, p: ChannelMixer) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    M = np.array([p.red, p.green, p.blue], np.float32)
    if p.monochrome:
        g = (rgb @ M[0])[..., None]
        out = np.repeat(g, 3, -1)
    else:
        out = rgb @ M.T
    return _join_alpha(out, alpha)


class ReplaceColor(Op):
    """Swap one colour for another (e.g. a red jacket to blue), keeping shading.
    tolerance 0-1 (how far from 'source' still counts), softness 0-1."""
    source: Color
    target: Color
    tolerance: float = 0.25
    softness: float = 0.1


def replace_color(im: Image.Image, p: ReplaceColor) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    hsv = I._rgb_to_hsv(rgb)
    src = np.array(parse_color(p.source)[:3], np.float32)[None, None] / 255
    tgt = np.array(parse_color(p.target)[:3], np.float32)[None, None] / 255
    sh, th = I._rgb_to_hsv(src)[0, 0], I._rgb_to_hsv(tgt)[0, 0]
    dh = np.abs((hsv[..., 0] - sh[0] + 0.5) % 1 - 0.5) * 2
    ds = np.abs(hsv[..., 1] - sh[1])
    d = np.sqrt(dh ** 2 * (0.5 + hsv[..., 1]) + ds ** 2 * 0.5)
    w = np.clip((p.tolerance + max(1e-3, p.softness) - d) / max(1e-3, p.softness), 0, 1)
    new = hsv.copy()
    new[..., 0] = th[0]
    new[..., 1] = np.clip(hsv[..., 1] * (th[1] / max(1e-3, sh[1])), 0, 1)
    new[..., 2] = np.clip(hsv[..., 2] * (th[2] / max(1e-3, sh[2])), 0, 1)
    out = I._hsv_to_rgb(new)
    return _join_alpha(rgb * (1 - w[..., None]) + out * w[..., None], alpha)


class ColorMatch(Op):
    """Match this photo's colour and tone to a reference photo (path). strength 0-1."""
    path: str
    strength: float = 0.8


def _to_lab_like(rgb):
    # decorrelated opponent space (cheap approximation of Lab)
    M = np.array([[0.2126, 0.7152, 0.0722], [0.5, -0.4542, -0.0458], [-0.1146, -0.3854, 0.5]], np.float32)
    return rgb @ M.T, M


def color_match(im: Image.Image, p: ColorMatch, resolve) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    with I.load_image(resolve(p.path)) as r:
        ref = to_rgba(r.copy())
    ref.thumbnail((512, 512))
    rrgb, ra = _split_alpha(ref)
    sel = ra[..., 0] > 0.5
    rrgb = rrgb[sel] if sel.any() else rrgb.reshape(-1, 3)
    src_lab, M = _to_lab_like(rgb)
    ref_lab = rrgb.reshape(-1, 3) @ M.T
    flat = src_lab.reshape(-1, 3)
    out = (flat - flat.mean(0)) / (flat.std(0) + 1e-6) * ref_lab.std(0) + ref_lab.mean(0)
    out = out.reshape(src_lab.shape) @ np.linalg.inv(M).T
    s = max(0.0, min(1.0, p.strength))
    return _join_alpha(rgb * (1 - s) + out * s, alpha)


class WhiteBalance(Op):
    """Fix a colour cast. method: gray_world (average is neutral), white_patch (brightest is white),
    or point: x,y of something that should be neutral grey/white. strength 0-1."""
    method: Literal["gray_world", "white_patch", "point"] = "gray_world"
    x: Optional[int] = None
    y: Optional[int] = None
    strength: float = 1.0


def white_balance(im: Image.Image, p: WhiteBalance) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    if p.method == "gray_world":
        ref = rgb.reshape(-1, 3).mean(0)
    elif p.method == "white_patch":
        flat = rgb.reshape(-1, 3)
        L = flat.mean(1)
        ref = flat[L >= np.percentile(L, 99)].mean(0)
    else:
        if p.x is None or p.y is None:
            raise MediaError("white_balance point needs x and y")
        x0, y0 = max(0, p.x - 3), max(0, p.y - 3)
        ref = rgb[y0:p.y + 4, x0:p.x + 4].reshape(-1, 3).mean(0)
    gain = ref.mean() / np.maximum(ref, 1e-3)
    gain = 1 + (gain - 1) * max(0.0, min(1.0, p.strength))
    return _join_alpha(rgb * gain, alpha)


class Dehaze(Op):
    """Cut through haze / fog (positive amount 0-1) or add a soft haze (negative)."""
    amount: float = 0.5


def dehaze(im: Image.Image, p: Dehaze) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    a = max(-1.0, min(1.0, p.amount))
    if a < 0:
        out = rgb * (1 + a * 0.4) + (-a * 0.4) * 0.85
        return _join_alpha(out, alpha)
    dark = rgb.min(-1)
    dark_im = Image.fromarray((dark * 255).astype(np.uint8), "L").filter(ImageFilter.MinFilter(7))
    dark_im = dark_im.filter(ImageFilter.GaussianBlur(max(3, min(im.size) // 60)))
    d = np.asarray(dark_im, np.float32) / 255
    A = np.percentile(rgb.reshape(-1, 3), 99.5, axis=0)
    t = np.clip(1 - 0.95 * a * d / max(1e-3, float(A.mean())), 0.15, 1)[..., None]
    out = (rgb - A) / t + A
    return _join_alpha(out, alpha)


# ---------------------------------------------------------------- geometry

def _sample_bilinear(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = arr.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(ys).astype(int), 0, H - 1)
    x1, y1 = np.clip(x0 + 1, 0, W - 1), np.clip(y0 + 1, 0, H - 1)
    fx, fy = np.clip(xs - x0, 0, 1)[..., None], np.clip(ys - y0, 0, 1)[..., None]
    out = (arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x1] * fx * (1 - fy)
           + arr[y1, x0] * (1 - fx) * fy + arr[y1, x1] * fx * fy)
    inside = ((xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1))[..., None]
    return np.where(inside, out, 0)


def _perspective_coeffs(dst: list[tuple[float, float]], src: list[tuple[float, float]]) -> list[float]:
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


class Perspective(Op):
    """Straighten or skew. Either corners = the 4 points [[x,y] top-left, top-right, bottom-right,
    bottom-left] of a tilted thing (document, screen, sign) to flatten into a rectangle
    (width/height optional), or keystone_x / keystone_y (-1..1) to fix converging lines in architecture."""
    corners: Optional[list[list[float]]] = None
    width: Optional[int] = None
    height: Optional[int] = None
    keystone_x: float = 0
    keystone_y: float = 0


def perspective(im: Image.Image, p: Perspective) -> Image.Image:
    im = to_rgba(im)
    W, H = im.size
    if p.corners:
        if len(p.corners) != 4 or any(len(c) != 2 for c in p.corners):
            raise MediaError("corners must be 4 [x, y] points: top-left, top-right, bottom-right, bottom-left")
        (tl, tr, br, bl) = [tuple(map(float, c)) for c in p.corners]
        w = p.width or int(max(math.dist(tl, tr), math.dist(bl, br)))
        h = p.height or int(max(math.dist(tl, bl), math.dist(tr, br)))
        dst = [(0, 0), (w, 0), (w, h), (0, h)]
        c = _perspective_coeffs(dst, [tl, tr, br, bl])
        return im.transform((w, h), Image.PERSPECTIVE, c, Image.BICUBIC)
    kx, ky = max(-0.9, min(0.9, p.keystone_x)), max(-0.9, min(0.9, p.keystone_y))
    tl, tr, br, bl = [0.0, 0.0], [float(W), 0.0], [float(W), float(H)], [0.0, float(H)]
    vy = W * abs(ky) / 2  # keystone_y > 0: top was too narrow (buildings leaning in) -> widen the top
    if ky > 0:
        tl[0] += vy; tr[0] -= vy
    elif ky < 0:
        bl[0] += vy; br[0] -= vy
    hx = H * abs(kx) / 2  # keystone_x > 0: left edge was too short -> stretch the left
    if kx > 0:
        tl[1] += hx; bl[1] -= hx
    elif kx < 0:
        tr[1] += hx; br[1] -= hx
    c = _perspective_coeffs([(0, 0), (W, 0), (W, H), (0, H)], [tuple(tl), tuple(tr), tuple(br), tuple(bl)])
    return im.transform((W, H), Image.PERSPECTIVE, c, Image.BICUBIC)


class Lens(Op):
    """Lens effects: distortion 0..0.5 = barrel / fisheye bulge, -0.5..0 = pincushion (use the opposite
    sign to correct a real lens), chromatic_aberration (px of red/blue fringing at the edges).
    zoom: crop in; by default it zooms just enough to hide empty corners."""
    distortion: float = 0
    chromatic_aberration: float = 0
    zoom: Optional[float] = None


def lens(im: Image.Image, p: Lens) -> Image.Image:
    im = to_rgba(im)
    arr = np.asarray(im, np.float32)
    H, W = arr.shape[:2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cx, cy = (W - 1) / 2, (H - 1) / 2
    nx, ny = (xs - cx) / cx, (ys - cy) / cy
    r2 = nx * nx + ny * ny
    out = np.empty_like(arr)
    for ch in range(4):
        ca = 0.0
        if p.chromatic_aberration and ch in (0, 2):
            ca = (1 if ch == 0 else -1) * p.chromatic_aberration / max(W, H)
        zoom = p.zoom if p.zoom is not None else max(1.0, 1 + 2 * p.distortion)
        f = (1 + p.distortion * r2 + ca * 2) / max(0.1, zoom)
        out[..., ch] = _sample_bilinear(arr[..., ch:ch + 1], cx + nx * f * cx, cy + ny * f * cy)[..., 0]
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGBA")


class Mirror(Op):
    """Symmetry: copy one half onto the other. mode left (left half mirrored to the right), right, top,
    bottom, or quad (kaleidoscope from the top-left quarter)."""
    mode: Literal["left", "right", "top", "bottom", "quad"] = "left"


def mirror(im: Image.Image, p: Mirror) -> Image.Image:
    im = to_rgba(im)
    W, H = im.size
    out = im.copy()
    if p.mode in ("left", "quad"):
        half = im.crop((0, 0, W // 2, H))
        out.paste(ImageOps.mirror(half), (W - W // 2, 0))
    elif p.mode == "right":
        half = im.crop((W - W // 2, 0, W, H))
        out.paste(ImageOps.mirror(half), (0, 0))
    if p.mode in ("top", "quad"):
        src = out if p.mode == "quad" else im
        half = src.crop((0, 0, W, H // 2))
        out.paste(ImageOps.flip(half), (0, H - H // 2))
    elif p.mode == "bottom":
        half = im.crop((0, H - H // 2, W, H))
        out.paste(ImageOps.flip(half), (0, 0))
    return out


def _parse_aspect(aspect: str) -> float:
    try:
        a, b = aspect.replace("x", ":").split(":")
        r = float(a) / float(b)
        assert r > 0
        return r
    except Exception:  # noqa: BLE001
        raise MediaError(f"Bad aspect {aspect!r}; use e.g. '16:9', '1:1', '9:16'") from None


class SmartCrop(Op):
    """Crop to an aspect ratio (or exact width/height) keeping the most interesting part (detail,
    colour, faces-ish contrast) instead of the centre. zoom < 1 crops tighter (0.5 = half the size)."""
    aspect: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    zoom: float = 1.0


def _interest_map(im: Image.Image, scale: float) -> np.ndarray:
    small = im.convert("RGB").resize((max(8, int(im.width * scale)), max(8, int(im.height * scale))))
    edges = np.asarray(small.convert("L").filter(ImageFilter.FIND_EDGES), np.float32) / 255
    hsv = I._rgb_to_hsv(np.asarray(small, np.float32) / 255)
    sat = hsv[..., 1] * hsv[..., 2]
    m = edges * 0.7 + sat * 0.3
    # gentle centre bias so ties fall to the middle
    h, w = m.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    return m * (1.15 - 0.15 * (xx ** 2 + yy ** 2))


def smart_crop(im: Image.Image, p: SmartCrop) -> Image.Image:
    W, H = im.size
    if p.width and p.height:
        r = p.width / p.height
    elif p.aspect:
        r = _parse_aspect(p.aspect)
    else:
        raise MediaError("smart_crop needs aspect (e.g. '9:16') or width and height")
    cw, ch = (W, int(W / r)) if W / H < r else (int(H * r), H)
    z = max(0.1, min(1.0, p.zoom))
    cw, ch = max(1, int(cw * z)), max(1, int(ch * z))
    scale = min(1.0, 256 / max(W, H))
    m = _interest_map(im, scale)
    integ = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sh, sw = m.shape
    bw, bh = max(1, int(cw * sw / W)), max(1, int(ch * sh / H))
    best, bx, by = -1.0, 0, 0
    for y in range(0, sh - bh + 1):
        for x in range(0, sw - bw + 1, max(1, (sw - bw) // 64 or 1)):
            s = integ[y + bh, x + bw] - integ[y, x + bw] - integ[y + bh, x] + integ[y, x]
            if s > best:
                best, bx, by = s, x, y
    x0 = int(round(bx * W / sw))
    y0 = int(round(by * H / sh))
    x0, y0 = min(max(0, x0), W - cw), min(max(0, y0), H - ch)
    out = im.crop((x0, y0, x0 + cw, y0 + ch))
    if p.width and p.height:
        out = out.resize((p.width, p.height), Image.LANCZOS)
    return out


class FitBlur(Op):
    """Fit the whole photo into a new aspect ratio / size with a blurred, enlarged copy filling the
    empty space (great for turning a landscape photo into a 9:16 story)."""
    aspect: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    blur: float = 40
    darken: float = 0.25
    background: Optional[Color] = Field(None, description="use a solid colour instead of the blurred fill")


def fit_blur(im: Image.Image, p: FitBlur) -> Image.Image:
    im = to_rgba(im)
    W, H = im.size
    if p.width and p.height:
        tw, th = p.width, p.height
    elif p.aspect:
        r = _parse_aspect(p.aspect)
        tw, th = (W, int(round(W / r))) if W / H > r else (int(round(H * r)), H)
    else:
        raise MediaError("fit_blur needs aspect or width and height")
    if p.background is not None:
        bg = Image.new("RGBA", (tw, th), parse_color(p.background))
    else:
        bg = ImageOps.fit(im, (tw, th), Image.LANCZOS)
        small = bg.resize((max(1, tw // 4), max(1, th // 4)))
        bg = small.filter(ImageFilter.GaussianBlur(max(1, p.blur / 4))).resize((tw, th), Image.BICUBIC)
        if p.darken:
            bg = Image.blend(bg, Image.new("RGBA", bg.size, (0, 0, 0, 255)), max(0.0, min(1.0, p.darken)))
    fg = ImageOps.contain(im, (tw, th), Image.LANCZOS)
    bg.alpha_composite(fg, ((tw - fg.width) // 2, (th - fg.height) // 2))
    return bg


# ---------------------------------------------------------------- retouching

class Region(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: Length
    y: Length
    width: Optional[Length] = None
    height: Optional[Length] = None
    radius: Optional[Length] = Field(None, description="circle of this radius centred on x,y instead of a box")


def _regions_mask(im: Image.Image, regions: list[Region], grow: int = 0) -> Image.Image:
    W, H = im.size
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    for r in regions:
        x, y = _len(r.x, W), _len(r.y, H)
        if r.radius is not None:
            rad = _len(r.radius, min(W, H)) + grow
            d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=255)
        else:
            w, h = _len(r.width, W, 32), _len(r.height, H, 32)
            d.rectangle((x - grow, y - grow, x + w + grow - 1, y + h + grow - 1), fill=255)
    return L


class Redact(Op):
    """Hide parts of an image (faces, plates, private text): regions as boxes {x,y,width,height} or
    circles {x,y,radius}. style blur, pixelate or solid (color)."""
    regions: list[Region] = Field(..., min_length=1)
    style: Literal["blur", "pixelate", "solid"] = "blur"
    strength: float = 1.0
    color: Color = "black"


def redact(im: Image.Image, p: Redact) -> Image.Image:
    im = to_rgba(im)
    mask = _regions_mask(im, p.regions)
    s = max(0.1, p.strength)
    if p.style == "blur":
        cover = im.filter(ImageFilter.GaussianBlur(max(4, min(im.size) / 40 * s)))
    elif p.style == "pixelate":
        b = max(4, int(min(im.size) / 40 * s))
        cover = im.resize((max(1, im.width // b), max(1, im.height // b)), Image.BILINEAR).resize(im.size, Image.NEAREST)
    else:
        cover = Image.new("RGBA", im.size, parse_color(p.color))
    return Image.composite(cover, im, mask)


class Heal(Op):
    """Remove small blemishes, dust, wires or objects by filling regions from their surroundings
    (content-aware-style fill). regions as boxes or circles; works best on small areas over texture/sky."""
    regions: list[Region] = Field(..., min_length=1)
    grow: int = 2
    texture: float = Field(0.5, description="0-1 noise matched to the surroundings so the fill isn't smooth")


def _diffuse_fill(arr: np.ndarray, mask: np.ndarray, iters: int) -> np.ndarray:
    out = arr.copy()
    known = ~mask
    if known.any():
        out[mask] = arr[known].mean(0)
    for _ in range(iters):
        avg = (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4
        out[mask] = avg[mask]
    return out


def heal(im: Image.Image, p: Heal) -> Image.Image:
    im = to_rgba(im)
    M = np.asarray(_regions_mask(im, p.regions, p.grow), np.float32) / 255 > 0.5
    if not M.any():
        return im
    arr = np.asarray(im, np.float32)
    ys, xs = np.where(M)
    pad = int(max(np.ptp(ys), np.ptp(xs)) * 0.6) + 8
    y0, y1 = max(0, ys.min() - pad), min(im.height, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(im.width, xs.max() + pad + 1)
    sub, sm = arr[y0:y1, x0:x1], M[y0:y1, x0:x1]
    # coarse-to-fine diffusion so large holes fill quickly
    h, w = sm.shape
    fill = None
    for f in (8, 4, 2, 1):
        sw, shh = max(2, w // f), max(2, h // f)
        s_im = np.asarray(Image.fromarray(np.clip(sub, 0, 255).astype(np.uint8), "RGBA").resize((sw, shh), Image.BOX), np.float32)
        s_m = np.asarray(Image.fromarray(sm.astype(np.uint8) * 255).resize((sw, shh), Image.BOX)) > 0
        if fill is not None:
            prev = np.asarray(Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8), "RGBA").resize((sw, shh), Image.BILINEAR), np.float32)
            s_im[s_m] = prev[s_m]
            s_im = s_im.copy()
            known = ~s_m
            out = s_im.copy()
            for _ in range(40):
                avg = (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4
                out[s_m] = avg[s_m]
            out[known] = s_im[known]
            fill = out
        else:
            fill = _diffuse_fill(s_im, s_m, 200)
    fill = fill[:h, :w]
    if p.texture > 0:
        ring = np.asarray(_regions_mask(im, p.regions, p.grow + 12), np.float32)[y0:y1, x0:x1] / 255 > 0.5
        ring &= ~sm
        if ring.any():
            sd = sub[ring][:, :3].std(0).mean() * 0.5 * p.texture
            rng = np.random.default_rng(0)
            fill[..., :3] += rng.normal(0, sd, fill[..., :3].shape) * sm[..., None]
    soft = np.asarray(Image.fromarray(sm.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1.5)), np.float32)[..., None] / 255
    sub2 = sub * (1 - soft) + fill * soft
    arr = arr.copy()
    arr[y0:y1, x0:x1] = sub2
    return Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")


# ---------------------------------------------------------------- effects

class Glitch(Op):
    """Digital glitch: RGB split, shifted slices and scanlines. amount 0-1, seed for repeatable results."""
    amount: float = 0.5
    seed: int = 1
    scanlines: bool = True


def glitch(im: Image.Image, p: Glitch) -> Image.Image:
    im = to_rgba(im)
    arr = np.asarray(im).copy()
    H, W = arr.shape[:2]
    a = max(0.0, min(1.0, p.amount))
    rng = random.Random(p.seed)
    shift = int(W * 0.02 * a) + 1
    arr[..., 0] = np.roll(arr[..., 0], shift, 1)
    arr[..., 2] = np.roll(arr[..., 2], -shift, 1)
    for _ in range(int(4 + 20 * a)):
        y = rng.randrange(0, H)
        h = rng.randrange(1, max(2, int(H * 0.06 * a) + 2))
        dx = rng.randint(-int(W * 0.08 * a) - 1, int(W * 0.08 * a) + 1)
        arr[y:y + h] = np.roll(arr[y:y + h], dx, 1)
    if p.scanlines:
        arr[::3, :, :3] = (arr[::3, :, :3] * 0.8).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


class DropShadow(Op):
    """Add a soft shadow behind a cut-out (uses transparency). The canvas grows to fit the shadow."""
    offset: list[int] = [12, 16]
    blur: float = 14
    color: Color = [0, 0, 0, 150]
    spread: int = 0


def drop_shadow(im: Image.Image, p: DropShadow) -> Image.Image:
    im = to_rgba(im)
    a = im.getchannel("A")
    if p.spread > 0:
        a = a.filter(ImageFilter.MaxFilter(min(31, p.spread * 2 + 1)))
    pad_ = int(p.blur * 2 + max(abs(p.offset[0]), abs(p.offset[1])) + p.spread)
    W, H = im.width + pad_ * 2, im.height + pad_ * 2
    col = parse_color(p.color)
    sh_alpha = Image.new("L", (W, H), 0)
    sh_alpha.paste(a, (pad_ + p.offset[0], pad_ + p.offset[1]))
    sh_alpha = sh_alpha.filter(ImageFilter.GaussianBlur(p.blur))
    sh_alpha = sh_alpha.point(lambda v: v * col[3] // 255)
    shadow = Image.new("RGBA", (W, H), tuple(col[:3]) + (0,))
    shadow.putalpha(sh_alpha)
    shadow.alpha_composite(im, (pad_, pad_))
    return shadow


class Outline(Op):
    """Draw a sticker-style outline around a cut-out (uses transparency)."""
    width: int = 8
    color: Color = "white"


def outline(im: Image.Image, p: Outline) -> Image.Image:
    im = to_rgba(im)
    w = max(1, p.width)
    pad_ = w + 2
    canvas = Image.new("RGBA", (im.width + pad_ * 2, im.height + pad_ * 2), (0, 0, 0, 0))
    canvas.paste(im, (pad_, pad_))
    a = canvas.getchannel("A").filter(ImageFilter.GaussianBlur(w / 2))
    a = a.point(lambda v: 255 if v > 8 else int(v * 32))
    a = a.filter(ImageFilter.MaxFilter(min(31, (w // 2) * 2 + 1)))
    ring = Image.new("RGBA", canvas.size, parse_color(p.color))
    ring.putalpha(a)
    ring.alpha_composite(canvas)
    return ring


class Watermark(Op):
    """Add a watermark: text or an image (path). tile=true repeats it diagonally over the whole image."""
    text: Optional[str] = None
    path: Optional[str] = None
    opacity: float = 0.3
    size: int = 36
    color: Color = "white"
    width: Optional[int] = Field(None, description="image watermark width px (default 15% of image)")
    tile: bool = False
    angle: float = -30
    spacing: float = 1.6
    anchor: ANCHORS = "bottom_right"
    margin: int = 24


def watermark(im: Image.Image, p: Watermark, resolve) -> Image.Image:
    im = to_rgba(im)
    if p.path:
        with I.load_image(resolve(p.path)) as s:
            mark = to_rgba(s.copy())
        tw = p.width or max(16, int(im.width * 0.15))
        mark = mark.resize((tw, max(1, round(mark.height * tw / mark.width))), Image.LANCZOS)
    elif p.text:
        mark = I.render_text_image(I.Text(text=p.text, size=p.size, color=p.color, bold=True))
    else:
        raise MediaError("watermark needs text or path")
    a = mark.getchannel("A").point(lambda v: int(v * max(0.0, min(1.0, p.opacity))))
    mark.putalpha(a)
    if not p.tile:
        x, y = I.anchor_xy(p.anchor, mark.width, mark.height, im.width, im.height, p.margin)
        return I.composite_layer(im, mark, x, y)
    mark = mark.rotate(p.angle, resample=Image.BICUBIC, expand=True)
    mw, mh = mark.width, mark.height
    layer = Image.new("RGBA", (im.width + 2 * mw, im.height + 2 * mh), (0, 0, 0, 0))
    sx, sy = int(mw * p.spacing) + 1, int(mh * p.spacing) + 1
    for row, y in enumerate(range(0, im.height + mh, sy)):
        off = (sx // 2) if row % 2 else 0
        for x in range(off, im.width + mw, sx):
            layer.alpha_composite(mark, (x, y))
    out = im.copy()
    out.alpha_composite(layer.crop((mw // 2, mh // 2, mw // 2 + im.width, mh // 2 + im.height)))
    return out


class Border(Op):
    """Frame the photo: inner border (width px, colour) with optional rounded corners and a wider bottom
    edge for a polaroid look (bottom_extra px)."""
    width: int = 24
    color: Color = "white"
    bottom_extra: int = 0
    radius: int = 0


def border(im: Image.Image, p: Border) -> Image.Image:
    im = to_rgba(im)
    W, H = im.width + 2 * p.width, im.height + 2 * p.width + p.bottom_extra
    bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(bg).rounded_rectangle((0, 0, W - 1, H - 1), p.radius, fill=parse_color(p.color))
    bg.alpha_composite(im, (p.width, p.width))
    return bg


class Threshold(Op):
    """Pure black & white at a brightness level (0-255), e.g. for stencils or scanned documents.
    adaptive=true uses the local neighbourhood (better for uneven lighting)."""
    level: int = 128
    adaptive: bool = False
    block: int = 31


def threshold(im: Image.Image, p: Threshold) -> Image.Image:
    im = to_rgba(im)
    g = im.convert("L")
    if p.adaptive:
        local = g.filter(ImageFilter.BoxBlur(max(1, p.block // 2)))
        out = ImageChops.subtract(g, local, 1, 128 - (p.level - 128) // 4).point(lambda v: 255 if v >= 128 else 0)
    else:
        out = g.point(lambda v: 255 if v >= p.level else 0)
    res = out.convert("RGBA")
    res.putalpha(im.getchannel("A"))
    return res


class Bloom(Op):
    """Dreamy glow around bright areas. threshold 0-1 (only brighter parts glow), radius px, amount 0-2."""
    threshold: float = 0.7
    radius: float = 18
    amount: float = 0.8


def bloom(im: Image.Image, p: Bloom) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    L = _luma(rgb)
    bright = rgb * np.clip((L - p.threshold) / max(1e-3, 1 - p.threshold), 0, 1)
    b_im = Image.fromarray((np.clip(bright, 0, 1) * 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(p.radius))
    glow = np.asarray(b_im, np.float32) / 255
    out = 1 - (1 - rgb) * (1 - glow * p.amount)
    return _join_alpha(out, alpha)


class Halftone(Op):
    """Newspaper / pop-art dots. cell px size, angle degrees, colours of dots and paper."""
    cell: int = 10
    angle: float = 45
    color: Color = "black"
    paper: Color = "white"


def halftone(im: Image.Image, p: Halftone) -> Image.Image:
    im = to_rgba(im)
    W, H = im.size
    g = im.convert("L").rotate(p.angle, expand=True, fillcolor=255)
    cw = max(3, p.cell)
    out = Image.new("L", g.size, 255)
    d = ImageDraw.Draw(out)
    small = g.resize((max(1, g.width // cw), max(1, g.height // cw)), Image.BOX)
    sa = np.asarray(small, np.float32) / 255
    for yy in range(sa.shape[0]):
        for xx in range(sa.shape[1]):
            r = (1 - sa[yy, xx]) ** 0.5 * cw * 0.62
            if r > 0.3:
                cx, cy = xx * cw + cw / 2, yy * cw + cw / 2
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=0)
    out = out.rotate(-p.angle, expand=False, fillcolor=255)
    ox, oy = (out.width - W) // 2, (out.height - H) // 2
    out = out.crop((ox, oy, ox + W, oy + H))
    res = Image.composite(Image.new("RGBA", (W, H), parse_color(p.paper)),
                          Image.new("RGBA", (W, H), parse_color(p.color)), out)
    res.putalpha(im.getchannel("A"))
    return res


# ---------------------------------------------------------------- register

for _n, _m, _f, _paths in [
    ("selective", Selective, selective, True), ("mask_to_alpha", MaskToAlpha, mask_to_alpha, True),
    ("hsl", HSL, hsl, False), ("split_tone", SplitTone, split_tone, False),
    ("gradient_map", GradientMap, gradient_map, False), ("channel_mixer", ChannelMixer, channel_mixer, False),
    ("replace_color", ReplaceColor, replace_color, False), ("color_match", ColorMatch, color_match, True),
    ("white_balance", WhiteBalance, white_balance, False), ("dehaze", Dehaze, dehaze, False),
    ("perspective", Perspective, perspective, False), ("lens", Lens, lens, False), ("mirror", Mirror, mirror, False),
    ("smart_crop", SmartCrop, smart_crop, False), ("fit_blur", FitBlur, fit_blur, False),
    ("redact", Redact, redact, False), ("heal", Heal, heal, False), ("glitch", Glitch, glitch, False),
    ("drop_shadow", DropShadow, drop_shadow, False), ("outline", Outline, outline, False),
    ("watermark", Watermark, watermark, True), ("border", Border, border, False),
    ("threshold", Threshold, threshold, False), ("bloom", Bloom, bloom, False), ("halftone", Halftone, halftone, False),
]:
    I._reg(_n, _m, _f, _paths)


# ---------------------------------------------------------------- helpers for tools

SOCIAL_SIZES = {
    "instagram_square": (1080, 1080), "instagram_portrait": (1080, 1350), "instagram_story": (1080, 1920),
    "tiktok": (1080, 1920), "youtube_thumbnail": (1280, 720), "youtube_banner": (2560, 1440),
    "x_post": (1600, 900), "facebook_post": (1200, 630), "facebook_cover": (1640, 624),
    "linkedin_post": (1200, 627), "linkedin_banner": (1584, 396), "pinterest_pin": (1000, 1500),
    "og_image": (1200, 630), "desktop_wallpaper": (2560, 1440), "phone_wallpaper": (1170, 2532),
}


def palette(im: Image.Image, count: int = 6) -> list[dict[str, Any]]:
    small = to_rgba(im).copy()
    small.thumbnail((256, 256))
    a = np.asarray(small.getchannel("A"))
    rgb = small.convert("RGB")
    q = rgb.quantize(colors=max(1, min(16, count)), method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette() or []
    idx = np.asarray(q)[a > 16]
    total = max(1, idx.size)
    out = []
    for i, n in zip(*np.unique(idx, return_counts=True)):
        r, g, b = pal[i * 3:i * 3 + 3]
        out.append({"hex": f"#{r:02x}{g:02x}{b:02x}", "rgb": [r, g, b], "share": round(float(n) / total, 3)})
    return sorted(out, key=lambda c: -c["share"])


def palette_swatch(colors: list[dict[str, Any]], w: int = 600, h: int = 120) -> Image.Image:
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    x = 0.0
    for c in colors:
        cw = w * c["share"] / max(1e-6, sum(k["share"] for k in colors))
        d.rectangle((int(x), 0, int(x + cw), h), fill=tuple(c["rgb"]))
        x += cw
    return im


from . import inpaint  # noqa: E402,F401  (registers content_aware_fill)
