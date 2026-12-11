"""Image operations. Every op is a pure function PIL.Image -> PIL.Image with a typed params model,
so they can be called one at a time or chained in a single image_edit pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .core import HEIF_EXTS, RAW_EXTS, MediaError, explain_params, kind_of, load_font, open_image, parse_color

Color = Any  # "#rrggbb", "#rrggbbaa", "red", [r,g,b] or [r,g,b,a]


class Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


def unit_range(*names: str, limit: float = 1.0):
    """Validator for -1..1 sliders. Agents often send percentages (20 for +20%), which would wreck the picture,
    so say what the scale is instead of guessing."""

    @field_validator(*names)
    @classmethod
    def _check(cls, v: float, info):  # type: ignore[no-untyped-def]
        if v is not None and abs(v) > limit + 1e-9:
            raise ValueError(f"{info.field_name} goes from -{limit:g} to {limit:g} "
                             f"(for example 0.2 means +20%), got {v:g}")
        return v

    return _check


# ---------------------------------------------------------------- helpers

def to_rgba(im: Image.Image) -> Image.Image:
    return im if im.mode == "RGBA" else im.convert("RGBA")


def _split_alpha(im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(to_rgba(im), dtype=np.float32) / 255.0
    return a[..., :3], a[..., 3:4]


def _join_alpha(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
    out = np.concatenate([np.clip(rgb, 0, 1), alpha], axis=-1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0:1] * 0.2126 + rgb[..., 1:2] * 0.7152 + rgb[..., 2:3] * 0.0722


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rc = np.where(m, (mx - r) / np.where(m, d, 1), 0)
    gc = np.where(m, (mx - g) / np.where(m, d, 1), 0)
    bc = np.where(m, (mx - b) / np.where(m, d, 1), 0)
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(m, (h / 6.0) % 1.0, 0)
    s = np.where(mx > 1e-6, d / np.where(mx > 1e-6, mx, 1), 0)
    return np.stack([h, s, mx], -1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    choices = [np.stack(x, -1) for x in ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))]
    out = np.zeros(hsv.shape, dtype=np.float32)
    for k in range(6):
        out = np.where((i == k)[..., None], choices[k], out)
    return out


def anchor_xy(anchor: str, w: int, h: int, cw: int, ch: int, margin: int = 0) -> tuple[int, int]:
    """Position a w*h box inside cw*ch by anchor name (top_left, center, bottom_right, ...)."""
    a = anchor.lower().replace("-", "_")
    x = {"left": margin, "center": (cw - w) // 2, "right": cw - w - margin}
    y = {"top": margin, "center": (ch - h) // 2, "bottom": ch - h - margin}
    if a == "center":
        return x["center"], y["center"]
    parts = a.split("_")
    vy = next((p for p in parts if p in ("top", "bottom")), "center")
    hx = next((p for p in parts if p in ("left", "right")), "center")
    return x[hx], y[vy]


ANCHORS = Literal["top_left", "top", "top_right", "left", "center", "right", "bottom_left", "bottom", "bottom_right"]


# ---------------------------------------------------------------- geometry

class Crop(Op):
    """Crop to a box. Give x,y,width,height in pixels, OR aspect (e.g. '16:9') to take the largest
    centred crop of that ratio (anchor moves it)."""
    x: int = 0
    y: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    aspect: Optional[str] = Field(None, description="e.g. '1:1', '16:9', '9:16', '4:5'")
    anchor: ANCHORS = "center"


def crop(im: Image.Image, p: Crop) -> Image.Image:
    W, H = im.size
    if p.aspect:
        try:
            a, b = (float(v) for v in p.aspect.split(":"))
        except ValueError as e:
            raise MediaError(f"aspect must look like '16:9', got {p.aspect!r}") from e
        target = a / b
        if W / H > target:
            h, w = H, int(round(H * target))
        else:
            w, h = W, int(round(W / target))
        x, y = anchor_xy(p.anchor, w, h, W, H)
        return im.crop((x, y, x + w, y + h))
    w = p.width or (W - p.x)
    h = p.height or (H - p.y)
    if p.x < 0 or p.y < 0 or p.x + w > W or p.y + h > H or w <= 0 or h <= 0:
        raise MediaError(f"Crop box ({p.x},{p.y},{w}x{h}) is outside the {W}x{H} image.")
    return im.crop((p.x, p.y, p.x + w, p.y + h))


class Resize(Op):
    """Resize. mode: fit (inside box, keep ratio), fill (cover box then centre-crop), stretch,
    or give only width or only height to keep ratio. scale multiplies the current size."""
    width: Optional[int] = None
    height: Optional[int] = None
    scale: Optional[float] = None
    mode: Literal["fit", "fill", "stretch"] = "fit"
    resample: Literal["lanczos", "bicubic", "bilinear", "nearest"] = "lanczos"


_RS = {"lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR, "nearest": Image.NEAREST}


def resize(im: Image.Image, p: Resize) -> Image.Image:
    W, H = im.size
    rs = _RS[p.resample]
    if p.scale:
        return im.resize((max(1, round(W * p.scale)), max(1, round(H * p.scale))), rs)
    if p.width and not p.height:
        return im.resize((p.width, max(1, round(H * p.width / W))), rs)
    if p.height and not p.width:
        return im.resize((max(1, round(W * p.height / H)), p.height), rs)
    if not (p.width and p.height):
        raise MediaError("resize needs width, height, or scale.")
    if p.mode == "stretch":
        return im.resize((p.width, p.height), rs)
    if p.mode == "fit":
        r = min(p.width / W, p.height / H)
        return im.resize((max(1, round(W * r)), max(1, round(H * r))), rs)
    return ImageOps.fit(im, (p.width, p.height), rs)


class Rotate(Op):
    """Rotate counter-clockwise by degrees. expand grows the canvas so nothing is cut off."""
    degrees: float
    expand: bool = True
    fill: Color = [0, 0, 0, 0]


def rotate(im: Image.Image, p: Rotate) -> Image.Image:
    return to_rgba(im).rotate(p.degrees, resample=Image.BICUBIC, expand=p.expand, fillcolor=parse_color(p.fill))


class Flip(Op):
    """Mirror the image."""
    direction: Literal["horizontal", "vertical", "both"] = "horizontal"


def flip(im: Image.Image, p: Flip) -> Image.Image:
    if p.direction in ("horizontal", "both"):
        im = ImageOps.mirror(im)
    if p.direction in ("vertical", "both"):
        im = ImageOps.flip(im)
    return im


class Pad(Op):
    """Add a border / extend the canvas. Give equal padding with 'all', or per side.
    Or give canvas_width/canvas_height to letterbox the image onto a larger canvas."""
    all: int = 0
    top: int = 0
    right: int = 0
    bottom: int = 0
    left: int = 0
    canvas_width: Optional[int] = None
    canvas_height: Optional[int] = None
    anchor: ANCHORS = "center"
    color: Color = "black"


def pad(im: Image.Image, p: Pad) -> Image.Image:
    im = to_rgba(im)
    W, H = im.size
    if p.canvas_width or p.canvas_height:
        cw, ch = p.canvas_width or W, p.canvas_height or H
        canvas = Image.new("RGBA", (cw, ch), parse_color(p.color))
        x, y = anchor_xy(p.anchor, W, H, cw, ch)
        return composite_layer(canvas, im, x, y)
    t, r, b, l_ = (p.top or p.all, p.right or p.all, p.bottom or p.all, p.left or p.all)
    canvas = Image.new("RGBA", (W + l_ + r, H + t + b), parse_color(p.color))
    canvas.alpha_composite(im, (l_, t))
    return canvas


class RoundCorners(Op):
    """Round the corners (transparent outside)."""
    radius: int = 40


def round_corners(im: Image.Image, p: RoundCorners) -> Image.Image:
    im = to_rgba(im)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), p.radius, fill=255)
    im.putalpha(ImageChops.multiply(im.getchannel("A"), mask))
    return im


# ---------------------------------------------------------------- tone & colour

class Adjust(Op):
    """Tone/colour sliders. All default to 'no change'.
    exposure: EV stops (-3..3). brightness/contrast/saturation/vibrance: -1..1 (0 = none).
    gamma: >1 brightens mids. temperature: -1 (cool/blue)..1 (warm/orange). tint: -1 (green)..1 (magenta).
    hue_shift: degrees. highlights/shadows: -1..1 recovery/lift. clarity: -1..1 local contrast."""
    exposure: float = 0
    brightness: float = 0
    contrast: float = 0
    saturation: float = 0
    vibrance: float = 0
    gamma: float = 1.0
    temperature: float = 0
    tint: float = 0
    hue_shift: float = 0
    highlights: float = 0
    shadows: float = 0
    clarity: float = 0

    _units = unit_range("brightness", "contrast", "saturation", "vibrance", "temperature", "tint", "highlights",
                        "shadows", "clarity")
    _ev = unit_range("exposure", limit=5)


def adjust(im: Image.Image, p: Adjust) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    if p.exposure:
        rgb = rgb * (2.0 ** p.exposure)
    if p.temperature or p.tint:
        rgb = rgb * np.array([1 + 0.2 * p.temperature + 0.05 * p.tint,
                              1 - 0.1 * p.tint,
                              1 - 0.2 * p.temperature + 0.05 * p.tint], dtype=np.float32)
    if p.brightness:
        rgb = rgb + p.brightness * 0.5
    if p.highlights or p.shadows:
        L = np.clip(_luma(rgb), 0, 1)
        hmask = np.clip((L - 0.5) * 2, 0, 1) ** 2
        smask = np.clip((0.5 - L) * 2, 0, 1) ** 2
        rgb = rgb + p.highlights * 0.35 * hmask + p.shadows * 0.35 * smask
    if p.contrast:
        k = 1 + p.contrast if p.contrast < 0 else 1 / max(1e-3, 1 - p.contrast * 0.9)
        rgb = (rgb - 0.5) * k + 0.5
    if p.gamma and p.gamma != 1.0:
        rgb = np.clip(rgb, 0, 1) ** (1.0 / p.gamma)
    if p.clarity:
        base = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
        blur = np.asarray(base.filter(ImageFilter.GaussianBlur(max(2, min(base.size) / 60))), np.float32) / 255
        rgb = rgb + p.clarity * (rgb - blur)
    if p.saturation or p.vibrance:
        L = _luma(rgb)
        sat_k = 1 + p.saturation
        if p.vibrance:
            cur = rgb.max(-1, keepdims=True) - rgb.min(-1, keepdims=True)
            sat_k = sat_k * (1 + p.vibrance * (1 - np.clip(cur, 0, 1)))
        rgb = L + (rgb - L) * sat_k
    if p.hue_shift:
        hsv = _rgb_to_hsv(np.clip(rgb, 0, 1))
        hsv[..., 0] = (hsv[..., 0] + p.hue_shift / 360.0) % 1.0
        rgb = _hsv_to_rgb(hsv)
    return _join_alpha(rgb, alpha)


class Levels(Op):
    """Input levels: map black_point..white_point (0-255) to full range, with midtone gamma."""
    black_point: int = 0
    white_point: int = 255
    gamma: float = 1.0
    output_black: int = 0
    output_white: int = 255


def levels(im: Image.Image, p: Levels) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    lo, hi = p.black_point / 255, max(p.white_point, p.black_point + 1) / 255
    x = np.clip((rgb - lo) / (hi - lo), 0, 1) ** (1 / p.gamma)
    x = p.output_black / 255 + x * (p.output_white - p.output_black) / 255
    return _join_alpha(x, alpha)


class Curves(Op):
    """Tone curves. Each is a list of [input, output] points in 0-255, e.g. an S-curve:
    [[0,0],[64,48],[192,208],[255,255]]. 'rgb' applies to all channels, then per channel."""
    rgb: Optional[list[list[float]]] = None
    red: Optional[list[list[float]]] = None
    green: Optional[list[list[float]]] = None
    blue: Optional[list[list[float]]] = None


def _curve_lut(points: list[list[float]]) -> np.ndarray:
    pts = sorted((float(a), float(b)) for a, b in points)
    if pts[0][0] > 0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < 255:
        pts.append((255.0, pts[-1][1]))
    xs, ys = zip(*pts)
    xs_a, ys_a = np.array(xs), np.array(ys)
    grid = np.arange(256, dtype=np.float64)
    # monotone cubic (Fritsch-Carlson) for smooth, non-overshooting curves
    n = len(xs_a)
    if n < 3:
        out = np.interp(grid, xs_a, ys_a)
    else:
        h = np.diff(xs_a)
        h[h == 0] = 1e-6
        d = np.diff(ys_a) / h
        m = np.zeros(n)
        m[0], m[-1] = d[0], d[-1]
        for i in range(1, n - 1):
            m[i] = 0 if d[i - 1] * d[i] <= 0 else 2 / (1 / d[i - 1] + 1 / d[i])
        idx = np.clip(np.searchsorted(xs_a, grid) - 1, 0, n - 2)
        t = (grid - xs_a[idx]) / h[idx]
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        out = h00 * ys_a[idx] + h10 * h[idx] * m[idx] + h01 * ys_a[idx + 1] + h11 * h[idx] * m[idx + 1]
    return np.clip(out, 0, 255).astype(np.uint8)


def curves(im: Image.Image, p: Curves) -> Image.Image:
    im = to_rgba(im)
    arr = np.asarray(im).copy()
    if p.rgb:
        lut = _curve_lut(p.rgb)
        arr[..., :3] = lut[arr[..., :3]]
    for i, ch in enumerate((p.red, p.green, p.blue)):
        if ch:
            arr[..., i] = _curve_lut(ch)[arr[..., i]]
    return Image.fromarray(arr, "RGBA")


class AutoEnhance(Op):
    """One-click fix: auto-contrast (clip cutoff % from each end), optional equalize and colour balance."""
    cutoff: float = 0.5
    equalize: bool = False
    auto_white_balance: bool = True


def auto_enhance(im: Image.Image, p: AutoEnhance) -> Image.Image:
    im = to_rgba(im)
    a = im.getchannel("A")
    rgb = im.convert("RGB")
    if p.auto_white_balance:
        arr = np.asarray(rgb, np.float32)
        means = arr.reshape(-1, 3).mean(0)
        arr = arr * (means.mean() / np.maximum(means, 1))
        rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    rgb = ImageOps.autocontrast(rgb, cutoff=p.cutoff)
    if p.equalize:
        rgb = ImageOps.equalize(rgb)
    out = rgb.convert("RGBA")
    out.putalpha(a)
    return out


class ColorBalance(Op):
    """Lift/gamma/gain-style colour wheels: shift shadows, midtones and highlights toward an RGB tint.
    Each is [r,g,b] in -1..1 (e.g. teal shadows [-0.1,0.05,0.15], orange highlights [0.15,0.05,-0.1])."""
    shadows: list[float] = [0, 0, 0]
    midtones: list[float] = [0, 0, 0]
    highlights: list[float] = [0, 0, 0]


def color_balance(im: Image.Image, p: ColorBalance) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    L = np.clip(_luma(rgb), 0, 1)
    ws = np.clip(1 - L * 2, 0, 1)
    wh = np.clip(L * 2 - 1, 0, 1)
    wm = 1 - ws - wh
    for w, v in ((ws, p.shadows), (wm, p.midtones), (wh, p.highlights)):
        rgb = rgb + w * np.array(v, dtype=np.float32) * 0.5
    return _join_alpha(rgb, alpha)


class ColorFilter(Op):
    """Preset looks: grayscale, sepia, invert, warm, cool, vintage, noir, teal_orange, fade, cross_process,
    posterize (bits), solarize (threshold). strength blends the look with the original (0-1)."""
    name: Literal["grayscale", "sepia", "invert", "warm", "cool", "vintage", "noir", "teal_orange",
                  "fade", "cross_process", "posterize", "solarize"]
    strength: float = 1.0
    bits: int = 4
    threshold: int = 128


def color_filter(im: Image.Image, p: ColorFilter) -> Image.Image:
    im = to_rgba(im)
    rgb, alpha = _split_alpha(im)
    L = _luma(rgb)
    n = p.name
    if n == "grayscale":
        out = np.repeat(L, 3, -1)
    elif n == "sepia":
        m = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], np.float32)
        out = rgb @ m.T
    elif n == "invert":
        out = 1 - rgb
    elif n == "warm":
        out = rgb * np.array([1.08, 1.0, 0.88], np.float32)
    elif n == "cool":
        out = rgb * np.array([0.9, 1.0, 1.1], np.float32)
    elif n == "vintage":
        out = (rgb * 0.85 + 0.08) * np.array([1.07, 1.0, 0.85], np.float32)
        out = L + (out - L) * 0.75
    elif n == "noir":
        out = np.repeat(np.clip((L - 0.5) * 1.5 + 0.5, 0, 1), 3, -1)
    elif n == "teal_orange":
        ws, wh = np.clip(1 - L * 2, 0, 1), np.clip(L * 2 - 1, 0, 1)
        out = rgb + ws * np.array([-0.08, 0.03, 0.1], np.float32) + wh * np.array([0.1, 0.03, -0.08], np.float32)
        out = L + (out - L) * 1.15
    elif n == "fade":
        out = rgb * 0.82 + 0.1
    elif n == "cross_process":
        out = np.stack([np.clip((rgb[..., 0] - 0.5) * 1.3 + 0.5, 0, 1),
                        np.clip(rgb[..., 1] * 1.05, 0, 1),
                        rgb[..., 2] * 0.75 + 0.12], -1)
    elif n == "posterize":
        levels_ = 2 ** max(1, min(8, p.bits))
        out = np.round(rgb * (levels_ - 1)) / (levels_ - 1)
    else:  # solarize
        t = p.threshold / 255
        out = np.where(rgb > t, 1 - rgb, rgb)
    s = max(0.0, min(1.0, p.strength))
    return _join_alpha(rgb * (1 - s) + out * s, alpha)


class Lut(Op):
    """Apply a .cube 3D LUT file (film emulation / colour grade). strength 0-1."""
    path: str
    strength: float = 1.0


def _load_cube(path: Path) -> np.ndarray:
    size, rows = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif line[0].isdigit() or line[0] in "-.":
            rows.append([float(v) for v in line.split()[:3]])
    if not size or len(rows) != size**3:
        raise MediaError(f"{path.name} is not a valid 3D .cube LUT.")
    return np.array(rows, np.float32).reshape(size, size, size, 3)  # [b][g][r]


def apply_lut_array(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    n = lut.shape[0]
    x = np.clip(rgb, 0, 1) * (n - 1)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    f = x - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    r1, g1, b1 = i1[..., 0], i1[..., 1], i1[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    c = lambda b, g, r: lut[b, g, r]  # noqa: E731
    c00 = c(b0, g0, r0) * (1 - fr) + c(b0, g0, r1) * fr
    c01 = c(b0, g1, r0) * (1 - fr) + c(b0, g1, r1) * fr
    c10 = c(b1, g0, r0) * (1 - fr) + c(b1, g0, r1) * fr
    c11 = c(b1, g1, r0) * (1 - fr) + c(b1, g1, r1) * fr
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    return c0 * (1 - fb) + c1 * fb


# ---------------------------------------------------------------- detail & effects

class Blur(Op):
    """Blur. kind: gaussian, box, motion (angle in degrees), or radial-free 'tilt_shift' (keeps a
    horizontal band sharp at focus 0-1 from top)."""
    radius: float = 4
    kind: Literal["gaussian", "box", "motion", "tilt_shift"] = "gaussian"
    angle: float = 0
    focus: float = 0.5
    band: float = 0.25


def blur(im: Image.Image, p: Blur) -> Image.Image:
    im = to_rgba(im)
    if p.kind == "gaussian":
        return im.filter(ImageFilter.GaussianBlur(p.radius))
    if p.kind == "box":
        return im.filter(ImageFilter.BoxBlur(p.radius))
    if p.kind == "motion":
        n = max(1, int(p.radius * 2))
        acc = np.zeros((im.height, im.width, 4), np.float32)
        dx, dy = math.cos(math.radians(p.angle)), -math.sin(math.radians(p.angle))
        for i in range(n):
            o = i - n / 2
            acc += np.asarray(ImageChops.offset(im, int(round(dx * o)), int(round(dy * o))), np.float32)
        return Image.fromarray((acc / n).astype(np.uint8), "RGBA")
    blurred = im.filter(ImageFilter.GaussianBlur(p.radius))
    ys = np.linspace(0, 1, im.height)[:, None]
    m = np.clip((np.abs(ys - p.focus) - p.band / 2) / max(0.05, p.band), 0, 1)
    mask = Image.fromarray((np.repeat(m, im.width, 1) * 255).astype(np.uint8), "L")
    return Image.composite(blurred, im, mask)


class Sharpen(Op):
    """Unsharp-mask sharpen. amount ~0.5-3, radius px, threshold 0-255."""
    amount: float = 1.0
    radius: float = 2
    threshold: int = 2


def sharpen(im: Image.Image, p: Sharpen) -> Image.Image:
    im = to_rgba(im)
    return im.filter(ImageFilter.UnsharpMask(radius=p.radius, percent=int(p.amount * 100), threshold=p.threshold))


class Denoise(Op):
    """Reduce noise with a median filter (size 3/5/7) and optional light blur."""
    size: Literal[3, 5, 7] = 3


def denoise(im: Image.Image, p: Denoise) -> Image.Image:
    im = to_rgba(im)
    a = im.getchannel("A")
    out = im.convert("RGB").filter(ImageFilter.MedianFilter(p.size)).convert("RGBA")
    out.putalpha(a)
    return out


class Vignette(Op):
    """Darken (positive strength) or lighten (negative) the edges. softness 0-1."""
    strength: float = 0.5
    softness: float = 0.6
    color: Color = "black"


def vignette(im: Image.Image, p: Vignette) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    inner = 1 - max(0.05, min(1, p.softness))
    m = np.clip((d - inner) / (1 - inner + 1e-6), 0, 1)[..., None] ** 1.5 * abs(p.strength)
    target = np.array(parse_color(p.color)[:3], np.float32) / 255 if p.strength >= 0 else np.ones(3, np.float32)
    return _join_alpha(rgb * (1 - m) + target * m, alpha)


class Grain(Op):
    """Film grain / noise. amount 0-1, monochrome or colour, size (1 = fine)."""
    amount: float = 0.15
    monochrome: bool = True
    size: float = 1.0
    seed: Optional[int] = None


def grain(im: Image.Image, p: Grain) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    h, w = rgb.shape[:2]
    rng = np.random.default_rng(p.seed)
    sh, sw = max(1, int(h / p.size)), max(1, int(w / p.size))
    noise = rng.normal(0, 1, (sh, sw, 1 if p.monochrome else 3)).astype(np.float32)
    if (sh, sw) != (h, w):
        chans = [np.asarray(Image.fromarray(noise[..., c]).resize((w, h), Image.BILINEAR)) for c in range(noise.shape[-1])]
        noise = np.stack(chans, -1)
    return _join_alpha(rgb + noise * p.amount * 0.25, alpha)


class Pixelate(Op):
    """Mosaic / pixel-art effect with blocks of block_size px. Optional region box to censor just part."""
    block_size: int = 12
    region: Optional[list[int]] = Field(None, description="[x, y, width, height]")


def pixelate(im: Image.Image, p: Pixelate) -> Image.Image:
    im = to_rgba(im)

    def px(x: Image.Image) -> Image.Image:
        small = x.resize((max(1, x.width // p.block_size), max(1, x.height // p.block_size)), Image.BILINEAR)
        return small.resize(x.size, Image.NEAREST)

    if p.region:
        x, y, w, h = p.region
        im = im.copy()
        im.paste(px(im.crop((x, y, x + w, y + h))), (x, y))
        return im
    return px(im)


class Stylize(Op):
    """Artistic filters: emboss, edges (find edges), contour, sketch (pencil), cartoon, oil (smoothing),
    glow (soft bloom), halftone_dots."""
    name: Literal["emboss", "edges", "contour", "sketch", "cartoon", "oil", "glow", "halftone_dots"]
    strength: float = 1.0


def stylize(im: Image.Image, p: Stylize) -> Image.Image:
    im = to_rgba(im)
    a = im.getchannel("A")
    rgb = im.convert("RGB")
    n = p.name
    if n == "emboss":
        out = rgb.filter(ImageFilter.EMBOSS)
    elif n == "edges":
        out = rgb.filter(ImageFilter.FIND_EDGES)
    elif n == "contour":
        out = rgb.filter(ImageFilter.CONTOUR)
    elif n == "sketch":
        g = ImageOps.grayscale(rgb)
        inv = ImageOps.invert(g).filter(ImageFilter.GaussianBlur(8))
        ga, ia = np.asarray(g, np.float32), np.asarray(inv, np.float32)
        dodge = np.clip(ga * 255 / np.maximum(1, 255 - ia), 0, 255).astype(np.uint8)
        out = Image.fromarray(dodge, "L").convert("RGB")
    elif n == "cartoon":
        smooth = rgb
        for _ in range(3):
            smooth = smooth.filter(ImageFilter.SMOOTH_MORE).filter(ImageFilter.MedianFilter(5))
        q = smooth.quantize(colors=12, method=Image.Quantize.MEDIANCUT).convert("RGB")
        edges = ImageOps.grayscale(rgb).filter(ImageFilter.FIND_EDGES).point(lambda v: 0 if v > 40 else 255)
        out = Image.composite(q, Image.new("RGB", rgb.size, "black"), edges)
    elif n == "oil":
        out = rgb.filter(ImageFilter.ModeFilter(7)).filter(ImageFilter.SMOOTH_MORE)
    elif n == "glow":
        bright = rgb.point(lambda v: max(0, v - 150) * 2.5).filter(ImageFilter.GaussianBlur(max(rgb.size) / 80))
        out = ImageChops.screen(rgb, bright)
    else:  # halftone_dots
        g = ImageOps.grayscale(rgb)
        cell = max(4, min(rgb.size) // 90)
        out = Image.new("L", rgb.size, 255)
        d = ImageDraw.Draw(out)
        small = np.asarray(g.resize((max(1, g.width // cell), max(1, g.height // cell))), np.float32) / 255
        for j in range(small.shape[0]):
            for i in range(small.shape[1]):
                r = (1 - small[j, i]) * cell * 0.7
                if r > 0.3:
                    cx, cy = i * cell + cell / 2, j * cell + cell / 2
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=0)
        out = out.convert("RGB")
    s = max(0.0, min(1.0, p.strength))
    out = Image.blend(rgb, out, s).convert("RGBA")
    out.putalpha(a)
    return out


class ChromaKey(Op):
    """Make a colour transparent (green screen). tolerance 0-1, softness 0-1 for a feathered edge.
    despill reduces colour fringing."""
    color: Color = "#00ff00"
    tolerance: float = 0.3
    softness: float = 0.1
    despill: bool = True


def chroma_key(im: Image.Image, p: ChromaKey) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    key = np.array(parse_color(p.color)[:3], np.float32) / 255
    dist = np.sqrt(((rgb - key) ** 2).sum(-1, keepdims=True)) / math.sqrt(3)
    a = np.clip((dist - p.tolerance) / max(1e-3, p.softness), 0, 1)
    if p.despill:
        k = int(np.argmax(key))
        others = [c for c in range(3) if c != k]
        cap = rgb[..., others].mean(-1)
        rgb = rgb.copy()
        rgb[..., k] = np.minimum(rgb[..., k], cap)
    return _join_alpha(rgb, alpha * a)


class Opacity(Op):
    """Scale the image's transparency (0 = invisible, 1 = unchanged)."""
    value: float = 0.5


def opacity(im: Image.Image, p: Opacity) -> Image.Image:
    rgb, alpha = _split_alpha(im)
    return _join_alpha(rgb, alpha * max(0.0, min(1.0, p.value)))


# ---------------------------------------------------------------- drawing & overlays

class Text(Op):
    """Draw text. Position with anchor (+margin) or exact x,y (top-left of the text box).
    Supports multi-line (\\n), stroke outline, drop shadow, background box, max_width word-wrap.
    font: file path or family name fragment ('Helvetica', 'DejaVu Sans', 'Inter')."""
    text: str
    size: int = 64
    color: Color = "white"
    font: Optional[str] = None
    bold: bool = False
    anchor: ANCHORS = "center"
    x: Optional[int] = None
    y: Optional[int] = None
    margin: int = 40
    align: Literal["left", "center", "right"] = "center"
    line_spacing: float = 1.15
    max_width: Optional[int] = Field(None, description="wrap lines to this pixel width")
    stroke_width: int = 0
    stroke_color: Color = "black"
    shadow: bool = False
    shadow_color: Color = [0, 0, 0, 160]
    shadow_offset: list[int] = [4, 4]
    shadow_blur: float = 4
    background: Optional[Color] = Field(None, description="box colour behind the text, e.g. [0,0,0,140]")
    background_padding: int = 16
    background_radius: int = 12
    rotation: float = 0
    opacity: float = 1.0
    fit: bool = Field(True, description="shrink the font (never grow) so the text fits inside the image "
                                         "minus margins; set false to allow overflow")


def _wrap(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> str:
    out_lines = []
    for para in text.split("\n"):
        words, line = para.split(" "), ""
        for w in words:
            trial = (line + " " + w).strip()
            if draw.textlength(trial, font=font) <= max_width or not line:
                line = trial
            else:
                out_lines.append(line)
                line = w
        out_lines.append(line)
    return "\n".join(out_lines)


def render_text_image(p: Text) -> Image.Image:
    """Render text (with stroke, shadow, box) onto a tight transparent image."""
    font = load_font(p.font, p.size, p.bold)
    probe_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    text = _wrap(p.text, font, p.max_width, probe_draw) if p.max_width else p.text
    spacing = int(p.size * (p.line_spacing - 1)) + 4
    l_, t, r, b = probe_draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing,
                                               align=p.align, stroke_width=p.stroke_width)
    l_, t, r, b = math.floor(l_), math.floor(t), math.ceil(r), math.ceil(b)
    pad_ = (p.background_padding if p.background else 0) + p.stroke_width + 2
    if p.shadow:
        pad_ += int(p.shadow_blur * 2 + max(abs(v) for v in p.shadow_offset))
    W, H = r - l_ + pad_ * 2, b - t + pad_ * 2
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ox, oy = pad_ - l_, pad_ - t
    if p.background:
        bp = p.background_padding
        ImageDraw.Draw(layer).rounded_rectangle(
            (pad_ - bp, pad_ - bp, pad_ + (r - l_) + bp, pad_ + (b - t) + bp),
            p.background_radius, fill=parse_color(p.background))
    if p.shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sh).multiline_text((ox + p.shadow_offset[0], oy + p.shadow_offset[1]), text, font=font,
                                          fill=parse_color(p.shadow_color), spacing=spacing, align=p.align,
                                          stroke_width=p.stroke_width, stroke_fill=parse_color(p.shadow_color))
        if p.shadow_blur:
            sh = sh.filter(ImageFilter.GaussianBlur(p.shadow_blur))
        layer.alpha_composite(sh)
    ImageDraw.Draw(layer).multiline_text((ox, oy), text, font=font, fill=parse_color(p.color), spacing=spacing,
                                         align=p.align, stroke_width=p.stroke_width,
                                         stroke_fill=parse_color(p.stroke_color))
    if p.rotation:
        layer = layer.rotate(p.rotation, resample=Image.BICUBIC, expand=True)
    if p.opacity < 1:
        layer = opacity(layer, Opacity(value=p.opacity))
    return layer


def fit_text(p: Text, max_w: int, max_h: int) -> Image.Image:
    """Render text, shrinking the font size until the result fits max_w x max_h (min 8px)."""
    layer = render_text_image(p)
    q = p
    while (layer.width > max_w or layer.height > max_h) and q.size > 8:
        scale = min(max_w / layer.width, max_h / layer.height)
        new_size = max(8, min(q.size - 1, int(q.size * scale * 0.98)))
        q = q.model_copy(update={"size": new_size})
        layer = render_text_image(q)
    return layer


def text(im: Image.Image, p: Text) -> Image.Image:
    im = to_rgba(im).copy()
    if p.fit and not p.rotation:
        layer = fit_text(p, max(16, im.width - 2 * p.margin), max(16, im.height - 2 * p.margin))
    else:
        layer = render_text_image(p)
    if p.x is not None and p.y is not None:
        x, y = p.x, p.y
    else:
        x, y = anchor_xy(p.anchor, layer.width, layer.height, im.width, im.height, p.margin)
    return composite_layer(im, layer, x, y)


BLEND_MODES = Literal["normal", "multiply", "screen", "overlay", "add", "subtract", "darken", "lighten",
                      "difference", "soft_light", "hard_light"]


def blend_arrays(base: np.ndarray, top: np.ndarray, mode: str) -> np.ndarray:
    if mode == "normal":
        return top
    if mode == "multiply":
        return base * top
    if mode == "screen":
        return 1 - (1 - base) * (1 - top)
    if mode == "overlay":
        return np.where(base < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    if mode == "hard_light":
        return np.where(top < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    if mode == "soft_light":
        return (1 - 2 * top) * base**2 + 2 * top * base
    if mode == "add":
        return np.clip(base + top, 0, 1)
    if mode == "subtract":
        return np.clip(base - top, 0, 1)
    if mode == "darken":
        return np.minimum(base, top)
    if mode == "lighten":
        return np.maximum(base, top)
    if mode == "difference":
        return np.abs(base - top)
    raise MediaError(f"Unknown blend mode {mode}")


def composite_layer(base: Image.Image, top: Image.Image, x: int, y: int, mode: str = "normal",
                    opacity_: float = 1.0) -> Image.Image:
    """Composite top onto base at (x, y) with a blend mode and opacity. Handles off-canvas positions."""
    base = to_rgba(base).copy()
    top = to_rgba(top)
    bx0, by0 = max(0, x), max(0, y)
    bx1, by1 = min(base.width, x + top.width), min(base.height, y + top.height)
    if bx1 <= bx0 or by1 <= by0:
        return base
    tc = top.crop((bx0 - x, by0 - y, bx1 - x, by1 - y))
    region = base.crop((bx0, by0, bx1, by1))
    b_rgb, b_a = _split_alpha(region)
    t_rgb, t_a = _split_alpha(tc)
    t_a = t_a * max(0.0, min(1.0, opacity_))
    blended = blend_arrays(b_rgb, t_rgb, mode)
    out_a = t_a + b_a * (1 - t_a)
    out_rgb = (blended * t_a + b_rgb * b_a * (1 - t_a)) / np.maximum(out_a, 1e-6)
    base.paste(_join_alpha(out_rgb, out_a), (bx0, by0))
    return base


class Overlay(Op):
    """Place another image on top (logo, watermark, sticker, texture). Position with anchor+margin or x,y.
    width scales the overlay (keeps ratio); width_percent sizes it relative to the base width."""
    path: str
    anchor: ANCHORS = "bottom_right"
    x: Optional[int] = None
    y: Optional[int] = None
    margin: int = 32
    width: Optional[int] = None
    width_percent: Optional[float] = None
    opacity: float = 1.0
    blend_mode: BLEND_MODES = "normal"
    rotation: float = 0


class Shape(Op):
    """Draw a shape: rectangle, rounded_rectangle, ellipse, line, polygon, arrow.
    box: [x0,y0,x1,y1] (for line/arrow: start and end points). points: [[x,y],...] for polygon."""
    kind: Literal["rectangle", "rounded_rectangle", "ellipse", "line", "polygon", "arrow"]
    box: Optional[list[float]] = None
    points: Optional[list[list[float]]] = None
    fill: Optional[Color] = None
    outline: Optional[Color] = "white"
    width: int = 4
    radius: int = 24


def shape(im: Image.Image, p: Shape) -> Image.Image:
    im = to_rgba(im).copy()
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fill = parse_color(p.fill) if p.fill is not None else None
    outline = parse_color(p.outline) if p.outline is not None else None
    if p.kind in ("polygon",):
        if not p.points:
            raise MediaError("polygon needs points: [[x,y],...]")
        d.polygon([tuple(pt) for pt in p.points], fill=fill, outline=outline, width=p.width)
    else:
        if not p.box or len(p.box) != 4:
            raise MediaError(f"{p.kind} needs box: [x0, y0, x1, y1]")
        b = tuple(p.box)
        if p.kind == "rectangle":
            d.rectangle(b, fill=fill, outline=outline, width=p.width)
        elif p.kind == "rounded_rectangle":
            d.rounded_rectangle(b, p.radius, fill=fill, outline=outline, width=p.width)
        elif p.kind == "ellipse":
            d.ellipse(b, fill=fill, outline=outline, width=p.width)
        else:
            col = outline or fill or (255, 255, 255, 255)
            d.line(b, fill=col, width=p.width)
            if p.kind == "arrow":
                x0, y0, x1, y1 = b
                ang = math.atan2(y1 - y0, x1 - x0)
                L = max(10, p.width * 4)
                pts = [(x1, y1), (x1 - L * math.cos(ang - 0.45), y1 - L * math.sin(ang - 0.45)),
                       (x1 - L * math.cos(ang + 0.45), y1 - L * math.sin(ang + 0.45))]
                d.polygon(pts, fill=col)
    im.alpha_composite(layer)
    return im


class Gradient(Op):
    """Paint a gradient over the image (e.g. dark fade at the bottom for captions). direction: vertical,
    horizontal, radial. colors go from start to end; use alpha for overlays: ['#00000000','#000000cc']."""
    colors: list[Color] = ["#00000000", "#000000cc"]
    direction: Literal["vertical", "horizontal", "radial"] = "vertical"
    blend_mode: BLEND_MODES = "normal"


def gradient_image(w: int, h: int, colors: list[Any], direction: str) -> Image.Image:
    cols = np.array([parse_color(c) for c in colors], np.float32) / 255
    if direction == "vertical":
        t = np.repeat(np.linspace(0, 1, h)[:, None], w, 1)
    elif direction == "horizontal":
        t = np.repeat(np.linspace(0, 1, w)[None, :], h, 0)
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        t = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    t = np.clip(t, 0, 1)
    seg = t * (len(cols) - 1)
    i = np.minimum(np.floor(seg).astype(int), len(cols) - 2) if len(cols) > 1 else np.zeros_like(seg, int)
    f = (seg - i)[..., None]
    if len(cols) == 1:
        out = np.broadcast_to(cols[0], (h, w, 4))
    else:
        out = cols[i] * (1 - f) + cols[i + 1] * f
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def gradient(im: Image.Image, p: Gradient) -> Image.Image:
    g = gradient_image(im.width, im.height, p.colors, p.direction)
    return composite_layer(im, g, 0, 0, p.blend_mode)


class RemoveBackground(Op):
    """Cut out the subject. method: auto (trained AI model, downloaded once; else corner flood),
    ai (AI model only; model fast | standard | best), rembg (if that package is installed),
    corner_flood (removes the plain background connected to the image edges; product shots / plain
    backdrops), or use chroma_key for green screens."""
    method: Literal["auto", "ai", "rembg", "corner_flood"] = "auto"
    model: Optional[str] = None
    tolerance: float = 0.12
    feather: float = 1.5


def remove_background(im: Image.Image, p: RemoveBackground) -> Image.Image:
    im = to_rgba(im)
    if p.method in ("auto", "ai"):
        from . import ai_models as AI

        want = p.model or AI.best_available() or (AI.DEFAULT if p.method == "ai" else None)
        if want is not None:
            try:
                rgb = np.asarray(im.convert("RGB"), np.float32) / 255
                m = AI.subject(rgb, want)
                a = np.asarray(im.getchannel("A"), np.float32) / 255 * m
                out = im.copy()
                out.putalpha(Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8), "L"))
                return out
            except MediaError:
                if p.method == "ai":
                    raise
    if p.method in ("auto", "rembg"):
        try:
            from rembg import remove  # type: ignore

            return to_rgba(remove(im))
        except ImportError:
            if p.method == "rembg":
                raise MediaError("rembg is not installed. Run `pip install 'ai-media-toolkit[ai]'`, "
                                 "or use method='corner_flood'.") from None
    rgb = np.asarray(im.convert("RGB"), np.float32) / 255
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, 0)
    close = np.sqrt(((rgb - bg) ** 2).sum(-1)) / math.sqrt(3) < p.tolerance
    # flood fill from the edges through "close" pixels
    from collections import deque

    seen = np.zeros((h, w), bool)
    q: deque = deque()
    for x in range(w):
        for y in (0, h - 1):
            if close[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if close[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and close[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    mask = Image.fromarray(((~seen) * 255).astype(np.uint8), "L")
    if p.feather:
        mask = mask.filter(ImageFilter.GaussianBlur(p.feather))
    im = im.copy()
    im.putalpha(ImageChops.multiply(im.getchannel("A"), mask))
    return im


class TrimTransparent(Op):
    """Crop away transparent (or uniform-colour) borders. padding keeps a margin."""
    padding: int = 0


def trim_transparent(im: Image.Image, p: TrimTransparent) -> Image.Image:
    im = to_rgba(im)
    bbox = im.getchannel("A").getbbox()
    if bbox is None or bbox == (0, 0, im.width, im.height):
        bg = Image.new("RGBA", im.size, im.getpixel((0, 0)))
        bbox = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 8 else 0).getbbox()
    if not bbox:
        return im
    x0, y0, x1, y1 = bbox
    pd = p.padding
    return im.crop((max(0, x0 - pd), max(0, y0 - pd), min(im.width, x1 + pd), min(im.height, y1 + pd)))


# ---------------------------------------------------------------- registry & pipeline

class OpSpec:
    def __init__(self, name: str, model: type[Op], fn: Callable[..., Image.Image], needs_paths: bool = False):
        self.name, self.model, self.fn, self.needs_paths = name, model, fn, needs_paths

    def describe(self) -> dict[str, Any]:
        schema = self.model.model_json_schema()
        return {"op": self.name, "description": (self.model.__doc__ or "").strip(),
                "params": schema.get("properties", {}), "required": schema.get("required", [])}


IMAGE_OPS: dict[str, OpSpec] = {}


def _reg(name: str, model: type[Op], fn: Callable, needs_paths: bool = False) -> None:
    IMAGE_OPS[name] = OpSpec(name, model, fn, needs_paths)


for _n, _m, _f in [
    ("crop", Crop, crop), ("resize", Resize, resize), ("rotate", Rotate, rotate), ("flip", Flip, flip),
    ("pad", Pad, pad), ("round_corners", RoundCorners, round_corners), ("adjust", Adjust, adjust),
    ("levels", Levels, levels), ("curves", Curves, curves), ("auto_enhance", AutoEnhance, auto_enhance),
    ("color_balance", ColorBalance, color_balance), ("filter", ColorFilter, color_filter), ("blur", Blur, blur),
    ("sharpen", Sharpen, sharpen), ("denoise", Denoise, denoise), ("vignette", Vignette, vignette),
    ("grain", Grain, grain), ("pixelate", Pixelate, pixelate), ("stylize", Stylize, stylize),
    ("chroma_key", ChromaKey, chroma_key), ("opacity", Opacity, opacity), ("text", Text, text),
    ("shape", Shape, shape), ("gradient", Gradient, gradient), ("remove_background", RemoveBackground, remove_background),
    ("trim", TrimTransparent, trim_transparent),
]:
    _reg(_n, _m, _f)
_reg("lut", Lut, None, needs_paths=True)  # type: ignore[arg-type]
_reg("overlay", Overlay, None, needs_paths=True)  # type: ignore[arg-type]


def apply_op(im: Image.Image, op: dict[str, Any], resolve: Callable[[str], Path]) -> Image.Image:
    """Apply one {op: name, ...params} dict. resolve turns a path string into a real input path."""
    if not isinstance(op, dict) or "op" not in op:
        raise MediaError(f"Each operation must be an object with an 'op' key, got {op!r}")
    name = op["op"]
    spec = IMAGE_OPS.get(name)
    if not spec:
        raise MediaError(_unknown_image(name))
    params = {k: v for k, v in op.items() if k != "op"}
    try:
        p = spec.model(**params)
    except ValidationError as e:
        raise MediaError(explain_params("image", name, e, list(spec.model.model_fields))) from None
    if name == "lut":
        lut = _load_cube(resolve(p.path))
        rgb, alpha = _split_alpha(im)
        out = apply_lut_array(rgb, lut)
        s = max(0.0, min(1.0, p.strength))
        return _join_alpha(rgb * (1 - s) + out * s, alpha)
    if name == "overlay":
        with load_image(resolve(p.path)) as ov_src:
            ov = to_rgba(ov_src.copy())
        tw = p.width or (int(im.width * p.width_percent / 100) if p.width_percent else None)
        if tw:
            ov = ov.resize((tw, max(1, round(ov.height * tw / ov.width))), Image.LANCZOS)
        if p.rotation:
            ov = ov.rotate(p.rotation, resample=Image.BICUBIC, expand=True)
        if p.x is not None and p.y is not None:
            x, y = p.x, p.y
        else:
            x, y = anchor_xy(p.anchor, ov.width, ov.height, im.width, im.height, p.margin)
        return composite_layer(im, ov, x, y, p.blend_mode, p.opacity)
    if spec.needs_paths:
        return spec.fn(im, p, resolve)
    return spec.fn(im, p)


def load_image(path: Path) -> Image.Image:
    try:
        im = open_image(path)
        return ImageOps.exif_transpose(im)
    except MediaError:
        raise
    except Exception as e:  # noqa: BLE001
        kind = kind_of(path)
        if kind == "video":
            raise MediaError(f"{path.name} is a video, not an image. Use video_edit for the whole clip, or "
                             f"video_extract_frames / video_thumbnails to get a still to edit.") from e
        if kind == "audio":
            raise MediaError(f"{path.name} is an audio file, not an image. Use audio_edit, or "
                             f"audio_waveform for a picture of it.") from e
        raise MediaError(f"Could not open image {path}: {e}") from e


def save_image(im: Image.Image, path: Path, quality: int = 92) -> Path:
    ext = path.suffix.lower()
    if ext in HEIF_EXTS:
        raise MediaError("Saving as HEIC isn't supported; use jpg, png or webp.")
    if ext in RAW_EXTS:
        raise MediaError("Camera RAW files are read-only; save the developed photo as jpg, tif, png or webp.")
    if ext in (".jpg", ".jpeg"):
        im = to_rgba(im)
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        bg.save(path, quality=quality, optimize=True, progressive=True)
    elif ext == ".webp":
        im.save(path, quality=quality, method=5)
    elif ext == ".gif":
        im.convert("RGBA").save(path)
    elif ext in (".bmp",):
        im.convert("RGB").save(path)
    else:
        im.save(path, optimize=ext == ".png")
    return path


from . import image_extra  # noqa: E402,F401  (registers more ops)


def _unknown_image(name):
    from .core import unknown_op_message
    from . import audio_ops as _A, image_ops as _I, video_ops as _V

    others = {"image": list(_I.IMAGE_OPS), "video": list(_V.VIDEO_OPS), "audio": list(_A.AUDIO_OPS)}
    others.pop("image")
    return unknown_op_message("image", name, list(IMAGE_OPS), others)
