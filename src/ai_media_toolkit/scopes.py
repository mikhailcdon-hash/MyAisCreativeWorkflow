"""Video scopes, like the ones on DaVinci Resolve's colour page or Premiere's Lumetri Scopes.

An AI can't eyeball a monitor, so scopes give it both a picture (waveform, RGB parade, vectorscope,
histogram in one sheet) and plain numbers: how much is clipped or crushed, where the midtones sit,
whether there is a colour cast, how saturated it is and whether skin tones sit on the skin-tone line.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .core import load_font

SCOPE_W, SCOPE_H = 512, 256


def _luma(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def _cbcr(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = arr.astype(np.float32) / 255.0
    y = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    cb = (a[..., 2] - y) / 1.8556
    cr = (a[..., 0] - y) / 1.5748
    return cb, cr


def _small(im: Image.Image, width: int = SCOPE_W) -> np.ndarray:
    im = im.convert("RGB")
    if im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
    return np.asarray(im)


def _density_to_image(counts: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """counts HxW -> RGB float image using a log-ish brightness."""
    if counts.max() <= 0:
        return np.zeros(counts.shape + (3,), np.float32)
    v = np.log1p(counts) / np.log1p(counts.max())
    v = np.clip(v * 1.6, 0, 1)
    return v[..., None] * np.array(color, np.float32)[None, None, :]


def _waveform(values: np.ndarray, height: int = SCOPE_H) -> np.ndarray:
    """values HxW in 0..255 -> counts (height x W): one column per image column, rows = level."""
    H, W = values.shape
    rows = np.clip((255 - values) / 255.0 * (height - 1), 0, height - 1).astype(np.int32)
    counts = np.zeros((height, W), np.float32)
    cols = np.broadcast_to(np.arange(W)[None, :], (H, W))
    np.add.at(counts, (rows.ravel(), cols.ravel()), 1)
    return counts


def _grid(draw: ImageDraw.ImageDraw, w: int, h: int, x0: int = 0) -> None:
    for lvl in (0, 25, 50, 75, 100):
        y = int((100 - lvl) / 100 * (h - 1))
        draw.line([(x0, y), (x0 + w, y)], fill=(70, 70, 70))


def waveform_image(arr: np.ndarray) -> Image.Image:
    counts = _waveform(_luma(arr))
    img = _density_to_image(counts, (120, 255, 140))
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").resize((SCOPE_W, SCOPE_H))
    _grid(ImageDraw.Draw(out), SCOPE_W, SCOPE_H)
    return out


def parade_image(arr: np.ndarray) -> Image.Image:
    third = SCOPE_W // 3
    out = Image.new("RGB", (third * 3, SCOPE_H))
    colors = [(255, 70, 70), (70, 255, 90), (90, 140, 255)]
    for c in range(3):
        counts = _waveform(arr[..., c].astype(np.float32))
        part = Image.fromarray(np.clip(_density_to_image(counts, colors[c]), 0, 255).astype(np.uint8), "RGB")
        out.paste(part.resize((third, SCOPE_H)), (c * third, 0))
    d = ImageDraw.Draw(out)
    _grid(d, third * 3, SCOPE_H)
    for c in (1, 2):
        d.line([(c * third, 0), (c * third, SCOPE_H)], fill=(90, 90, 90))
    return out


def vectorscope_image(arr: np.ndarray, size: int = SCOPE_H) -> Image.Image:
    cb, cr = _cbcr(arr)
    # Cb/Cr span about -0.5..0.5; plot so that 0.5 reaches the edge.
    xs = np.clip((cb / 0.5 + 1) / 2 * (size - 1), 0, size - 1).astype(np.int32)
    ys = np.clip((1 - (cr / 0.5 + 1) / 2) * (size - 1), 0, size - 1).astype(np.int32)
    counts = np.zeros((size, size), np.float32)
    np.add.at(counts, (ys.ravel(), xs.ravel()), 1)
    # colour each dot by its own hue at fixed brightness
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32)
    cbg = ((gx / (size - 1)) * 2 - 1) * 0.5
    crg = (1 - gy / (size - 1)) * 2 - 1
    crg *= 0.5
    yv = 0.55
    r = yv + 1.5748 * crg
    b = yv + 1.8556 * cbg
    g = (yv - 0.2126 * r - 0.0722 * b) / 0.7152
    hue = np.clip(np.stack([r, g, b], -1), 0, 1) * 255
    dens = np.log1p(counts) / max(1e-6, np.log1p(counts.max()))
    img = np.clip(hue * np.clip(dens * 1.8, 0, 1)[..., None], 0, 255).astype(np.uint8)
    out = Image.fromarray(img, "RGB")
    d = ImageDraw.Draw(out)
    c = size / 2
    for frac in (0.25, 0.5, 0.75, 1.0):
        rr = frac * (size / 2 - 2)
        d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=(60, 60, 60))
    d.line([(c, 0), (c, size)], fill=(50, 50, 50))
    d.line([(0, c), (size, c)], fill=(50, 50, 50))
    # skin-tone line at about 123 degrees (the "I" line), drawn from the centre outward
    ang = math.radians(123)
    d.line([(c, c), (c + math.cos(ang) * c, c - math.sin(ang) * c)], fill=(200, 160, 120))
    # targets for the primaries at 75%
    for col, rgb in (("R", (0.75, 0, 0)), ("G", (0, 0.75, 0)), ("B", (0, 0, 0.75)),
                     ("Cy", (0, 0.75, 0.75)), ("Mg", (0.75, 0, 0.75)), ("Yl", (0.75, 0.75, 0))):
        t = np.array([[rgb]], np.float32) * 255
        tcb, tcr = _cbcr(t)
        tx = (float(tcb[0, 0]) / 0.5 + 1) / 2 * (size - 1)
        ty = (1 - (float(tcr[0, 0]) / 0.5 + 1) / 2) * (size - 1)
        d.rectangle([tx - 5, ty - 5, tx + 5, ty + 5], outline=(160, 160, 160))
    return out


def histogram_image(arr: np.ndarray) -> Image.Image:
    out = np.zeros((SCOPE_H, SCOPE_W, 3), np.float32)
    colors = [(255, 60, 60), (60, 255, 80), (80, 130, 255)]
    for c in range(3):
        hist = np.bincount(arr[..., c].ravel(), minlength=256).astype(np.float32)
        hist = np.sqrt(hist / max(1.0, hist.max()))
        for i in range(256):
            x0, x1 = i * SCOPE_W // 256, (i + 1) * SCOPE_W // 256
            top = int(SCOPE_H - hist[i] * (SCOPE_H - 1))
            out[top:, x0:x1] += np.array(colors[c], np.float32) * 0.6
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def scope_sheet(im: Image.Image, title: str = "") -> Image.Image:
    arr = _small(im)
    tiles = [("Waveform (luma)", waveform_image(arr)), ("RGB parade", parade_image(arr)),
             ("Vectorscope", vectorscope_image(arr)), ("Histogram", histogram_image(arr))]
    pad, label = 10, 22
    thumb = im.convert("RGB").copy()
    thumb.thumbnail((SCOPE_W, SCOPE_H))
    tiles.insert(0, ("Picture" + (f" ({title})" if title else ""), thumb))
    cols = 2
    rows = math.ceil(len(tiles) / cols)
    W = cols * SCOPE_W + (cols + 1) * pad
    H = rows * (SCOPE_H + label) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    font = load_font(None, 15)
    for i, (name, tile) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (SCOPE_W + pad)
        y = pad + r * (SCOPE_H + label + pad)
        d.text((x, y), name, fill=(220, 220, 220), font=font)
        sheet.paste(tile, (x + (SCOPE_W - tile.width) // 2, y + label))
    return sheet


def scope_numbers(im: Image.Image) -> dict[str, Any]:
    """Plain-number readings an AI can act on."""
    arr = _small(im, 960)
    y = _luma(arr)
    n = float(y.size)
    cb, cr = _cbcr(arr)
    sat = np.sqrt(cb ** 2 + cr ** 2)
    a = arr.astype(np.float32)
    mx, mn = a.max(-1), a.min(-1)
    hsv_s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    p = lambda q: round(float(np.percentile(y, q)) / 255 * 100, 1)  # noqa: E731
    # skin-ish pixels: warm hues with moderate saturation; report their hue angle vs the skin line
    hue_deg = (np.degrees(np.arctan2(cr, cb)) + 360) % 360
    skin = (hue_deg > 95) & (hue_deg < 150) & (sat > 0.03) & (sat < 0.25) & (y > 40) & (y < 235)
    skin_share = float(skin.mean())
    mean_cb, mean_cr = float(cb.mean()), float(cr.mean())
    cast_strength = math.hypot(mean_cb, mean_cr)
    cast = "none"
    if cast_strength > 0.015:
        ang = (math.degrees(math.atan2(mean_cr, mean_cb)) + 360) % 360
        names = [(15, "magenta-blue"), (60, "magenta"), (100, "red"), (150, "orange/warm"), (200, "yellow"),
                 (250, "green"), (300, "cyan"), (345, "blue")]
        cast = next((nm for lim, nm in names if ang < lim), "magenta-blue")
    out: dict[str, Any] = {
        "luma_percent": {"black_point": p(0.5), "shadows": p(10), "midtones": p(50), "highlights": p(90),
                         "white_point": p(99.5), "average": round(float(y.mean()) / 255 * 100, 1)},
        "clipped_highlights_percent": round(float((a.max(-1) >= 254).sum()) / n * 100, 2),
        "crushed_shadows_percent": round(float((a.min(-1) <= 1).sum() / n) * 100, 2),
        "channel_averages": {k: round(float(a[..., i].mean()) / 255 * 100, 1) for i, k in enumerate("rgb")},
        "saturation": {"average": round(float(hsv_s.mean()) * 100, 1),
                       "very_saturated_percent": round(float((hsv_s > 0.85).mean()) * 100, 2)},
        "colour_cast": cast, "cast_strength": round(cast_strength * 100, 2),
        "contrast": round(p(95) - p(5), 1),
    }
    if skin_share > 0.02:
        skin_hue = float(np.median(hue_deg[skin]))
        out["skin_tones"] = {"share_percent": round(skin_share * 100, 1),
                             "hue_degrees": round(skin_hue, 1),
                             "off_skin_line_degrees": round(skin_hue - 123.0, 1)}
    hints = []
    if out["clipped_highlights_percent"] > 1:
        hints.append("highlights are clipping: lower exposure or highlights")
    if out["crushed_shadows_percent"] > 2:
        hints.append("shadows are crushed: lift shadows or the black point")
    if out["luma_percent"]["average"] < 25:
        hints.append("overall dark")
    elif out["luma_percent"]["average"] > 75:
        hints.append("overall bright")
    if out["contrast"] < 35:
        hints.append("flat/low contrast (log footage or haze?)")
    if cast != "none" and cast_strength > 0.03:
        hints.append(f"{cast} colour cast: try the white_balance op (method gray_world) or color_balance")
    if out["saturation"]["very_saturated_percent"] > 5:
        hints.append("some colours are very saturated (may break broadcast limits)")
    if "skin_tones" in out and abs(out["skin_tones"]["off_skin_line_degrees"]) > 12:
        hints.append("skin tones sit off the skin-tone line")
    out["hints"] = hints
    return out
