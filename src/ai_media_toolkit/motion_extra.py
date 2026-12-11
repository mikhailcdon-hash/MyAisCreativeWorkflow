"""Extra motion-graphics layer types, layer effects and templates.

Layer types added here (use them in a scene's "layers" like text/rect/image):

- counter:   animated number. {"type": "counter", "from": 0, "to": 12500, "count_duration": 2, "ease": "expo_out",
             "decimals": 0, "prefix": "$", "suffix": "+", "separator": ","} plus any text options (size, color, bold, font).
             Or animate "value" directly with keyframes.
- polygon:   regular polygon or star. {"type": "polygon", "sides": 6, "width": 300, "color": "#ff3d71"}
             {"type": "polygon", "star": true, "sides": 5, "inner_ratio": 0.45, ...}. Supports stroke_color, stroke_width, gradient.
- ring:      circular progress ring. {"type": "ring", "width": 400, "stroke_width": 30, "progress": 0.75,
             "color": accent, "track_color": [255,255,255,40]}. Animate "progress" 0-1.
- arrow:     {"type": "arrow", "from": [200, 800], "to": ["60%", "40%"], "stroke_width": 12, "head_size": 40}
             points from one spot to another (or give length + rotation instead). Animate "progress" 0-1 to draw it on.
- path:      a line through points in canvas pixels, drawn on like After Effects 'trim paths'.
             {"type": "path", "points": [[100,500],[400,300],[800,600]], "smooth": true, "closed": false,
             "stroke_width": 10, "color": "yellow", "progress": 1}. Animate "progress" to draw it on.
- particles: confetti / snow / sparkles / bubbles / embers / rain filling the frame.
             {"type": "particles", "kind": "confetti", "count": 200, "colors": [...], "seed": 1,
             "origin": ["50%", "60%"]  (confetti bursts from here; omit for confetti raining from the top)}

Layer effects usable on ANY layer:
- "drop_shadow": {"color": [0,0,0,160], "offset": [8, 8], "blur": 10}
- "glow": {"color": "#00f0ff", "radius": 18, "strength": 2}
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import motion as M
from .core import MediaError, parse_color

SS = 3  # supersampling for smooth vector shapes


def _num(st: dict[str, Any], key: str, default: float) -> float:
    v = st.get(key, default)
    return float(default if v is None else v)


def _col(c: Any) -> tuple[int, int, int, int]:
    return parse_color(M._cstr(c))


def _downsample(im: Image.Image) -> Image.Image:
    return im.resize((max(1, im.width // SS), max(1, im.height // SS)), Image.LANCZOS)


# ------------------------------------------------------------------ counter

def format_number(v: float, decimals: int = 0, separator: str = ",", prefix: str = "", suffix: str = "") -> str:
    s = f"{abs(v):,.{max(0, decimals)}f}"
    if separator != ",":
        s = s.replace(",", "\x00").replace(".", "." if separator != "." else ",").replace("\x00", separator)
    return f"{'-' if v < 0 else ''}{prefix}{s}{suffix}"


def _counter(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image | None:
    if "value" in st:
        v = float(st["value"])
    else:
        a, b = float(layer.get("from", 0)), float(layer.get("to", 100))
        d = float(layer.get("count_duration", 2.0))
        ease = M.EASINGS.get(layer.get("ease", "expo_out"))
        if ease is None:
            raise MediaError(f"Unknown easing {layer.get('ease')!r}. Options: {', '.join(M.EASINGS)}")
        f = 1.0 if d <= 0 else max(0.0, min(1.0, st["_local_t"] / d))
        v = a + (b - a) * ease(f)
    txt = format_number(v, int(layer.get("decimals", 0)), str(layer.get("separator", ",")),
                        str(layer.get("prefix", "")), str(layer.get("suffix", "")))
    return M._layer_sprite({"type": "text"}, {**st, "text": txt, "reveal": 1.0}, resolve, {}, -1)


# ------------------------------------------------------------------ shapes

def polygon_points(cx: float, cy: float, rx: float, ry: float, sides: int, star: bool, inner: float,
                   rotation_deg: float = -90) -> list[tuple[float, float]]:
    n = sides * 2 if star else sides
    pts = []
    for k in range(n):
        a = math.radians(rotation_deg) + 2 * math.pi * k / n
        r = inner if (star and k % 2) else 1.0
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    return pts


def _polygon(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image:
    sides = int(layer.get("sides", 5 if layer.get("star") else 6))
    if not 3 <= sides <= 64:
        raise MediaError("polygon sides must be between 3 and 64")
    w = _num(st, "width", 300)
    h = _num(st, "height", w)
    sw = _num(st, "stroke_width", 0)
    pad = sw + 2
    W, H = int((w + pad * 2) * SS), int((h + pad * 2) * SS)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pts = polygon_points(W / 2, H / 2, w * SS / 2, h * SS / 2, sides, bool(layer.get("star")),
                         float(layer.get("inner_ratio", 0.45)))
    d = ImageDraw.Draw(im)
    color = st.get("color", "white")
    if color is not None:
        d.polygon(pts, fill=_col(color))
    if st.get("gradient") and color is not None:
        from . import image_ops as I

        g = I.gradient_image(W, H, st["gradient"], st.get("gradient_direction", "horizontal"))
        g.putalpha(im.getchannel("A"))
        im = g
        d = ImageDraw.Draw(im)
    if sw > 0 and st.get("stroke_color"):
        d.line(pts + [pts[0]], fill=_col(st["stroke_color"]), width=int(sw * SS), joint="curve")
    return _downsample(im)


def _ring(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image:
    w = _num(st, "width", 300)
    thick = max(1.0, _num(st, "stroke_width", max(4, w * 0.08)))
    prog = max(0.0, min(1.0, _num(st, "progress", 1.0)))
    S = int((w + 4) * SS)
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    box = (2 * SS + thick * SS / 2, 2 * SS + thick * SS / 2, S - 2 * SS - thick * SS / 2, S - 2 * SS - thick * SS / 2)
    track = st.get("track_color", [255, 255, 255, 40])
    if track is not None:
        d.ellipse(box, outline=_col(track), width=int(thick * SS))
    if prog > 0:
        start = float(layer.get("start_angle", -90))
        end = start + 360 * prog
        d.arc(box, start, end, fill=_col(st.get("color", "white")), width=int(thick * SS))
        if layer.get("round_caps", True) and prog < 1:
            r = (box[2] - box[0]) / 2
            cx, cy = S / 2, S / 2
            for ang in (start, end):
                a = math.radians(ang)
                px, py = cx + r * math.cos(a), cy + r * math.sin(a)
                d.ellipse((px - thick * SS / 2, py - thick * SS / 2, px + thick * SS / 2, py + thick * SS / 2),
                          fill=_col(st.get("color", "white")))
    return _downsample(im)


def _arrow(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image:
    if layer.get("from") is not None and layer.get("to") is not None:
        W, H = st["_W"], st["_H"]
        (ax, ay), (bx, by) = [(M._rel(pt[0], W), M._rel(pt[1], H)) for pt in (layer["from"], layer["to"])]
        st["length"] = math.dist((ax, ay), (bx, by))
        st["x"], st["y"] = (ax + bx) / 2 + (st["x"] - W / 2 if "x" in layer else 0), (ay + by) / 2 + (st["y"] - H / 2 if "y" in layer else 0)
        st["rotation"] = float(st.get("rotation", 0)) + math.degrees(math.atan2(by - ay, bx - ax))
        st["anchor_point"] = "center"
    length = _num(st, "length", _num(st, "width", 300))
    thick = max(1.0, _num(st, "stroke_width", 10))
    head = _num(st, "head_size", thick * 3.5)
    prog = max(0.0, min(1.0, _num(st, "progress", 1.0)))
    W, H = int((length + 4) * SS), int((head * 2 + 4) * SS)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if prog <= 0:
        return _downsample(im)
    d = ImageDraw.Draw(im)
    col = _col(st.get("color", "white"))
    cy = H / 2
    x0 = 2 * SS
    tip = x0 + length * SS * prog
    shaft_end = max(x0, tip - head * SS * 0.8)
    d.line([(x0, cy), (shaft_end, cy)], fill=col, width=int(thick * SS))
    d.ellipse((x0 - thick * SS / 2, cy - thick * SS / 2, x0 + thick * SS / 2, cy + thick * SS / 2), fill=col)
    if layer.get("head", True):
        d.polygon([(tip, cy), (tip - head * SS, cy - head * SS * 0.6), (tip - head * SS, cy + head * SS * 0.6)], fill=col)
    return _downsample(im)


def _catmull(points: list[tuple[float, float]], closed: bool, steps: int = 16) -> list[tuple[float, float]]:
    pts = list(points)
    if len(pts) < 3:
        return pts
    ext = [pts[-1]] + pts + [pts[0], pts[1]] if closed else [pts[0]] + pts + [pts[-1]]
    out: list[tuple[float, float]] = []
    segs = len(pts) if closed else len(pts) - 1
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for s in range(steps):
            t = s / steps
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                                    + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3) for k in (0, 1)))
    out.append(pts[0] if closed else pts[-1])
    return out


def _trim(pts: list[tuple[float, float]], frac: float) -> list[tuple[float, float]]:
    if frac >= 1 or len(pts) < 2:
        return pts
    lens = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    target = sum(lens) * frac
    out = [pts[0]]
    acc = 0.0
    for (a, b), L in zip(zip(pts, pts[1:]), lens):
        if acc + L >= target:
            f = (target - acc) / L if L else 0
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            return out
        out.append(b)
        acc += L
    return out


def _path(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image:
    W, H = int(st["_W"]), int(st["_H"])
    raw = layer.get("points") or []
    if len(raw) < 2:
        raise MediaError("path needs at least 2 points: [[x, y], ...] in canvas pixels or '50%' strings")
    pts = [(M._rel(p[0], W), M._rel(p[1], H)) for p in raw]
    closed = bool(layer.get("closed", False))
    if layer.get("smooth", True):
        pts = _catmull(pts, closed)
    elif closed:
        pts = pts + [pts[0]]
    pts = _trim(pts, max(0.0, min(1.0, _num(st, "progress", 1.0))))
    im = Image.new("RGBA", (W * 2, H * 2), (0, 0, 0, 0))
    if len(pts) >= 2:
        thick = max(1.0, _num(st, "stroke_width", 8))
        col = _col(st.get("color", "white"))
        sp = [(x * 2, y * 2) for x, y in pts]
        d = ImageDraw.Draw(im)
        d.line(sp, fill=col, width=int(thick * 2), joint="curve")
        for x, y in (sp[0], sp[-1]):
            d.ellipse((x - thick, y - thick, x + thick, y + thick), fill=col)
    return im.resize((W, H), Image.LANCZOS)


# ------------------------------------------------------------------ particles

PARTICLE_KINDS = ["confetti", "snow", "sparkles", "bubbles", "embers", "rain", "hearts"]
DEFAULT_COLORS = {
    "confetti": ["#ff3d71", "#ffd93d", "#3dd5ff", "#7cff6b", "#b26bff", "#ff8c3d"],
    "snow": ["#ffffff"], "sparkles": ["#fff6d5", "#ffffff", "#ffd86b"], "bubbles": [[255, 255, 255, 200]],
    "embers": ["#ff9a3d", "#ff5a1f", "#ffd06b"], "rain": [[200, 220, 255, 170]], "hearts": ["#ff3d71", "#ff7aa8", "#ffffff"],
}


@lru_cache(maxsize=16)
def _particle_seed(kind: str, count: int, seed: int, W: int, H: int, burst: tuple | None, spread: float,
                   speed: float, duration: float) -> list[dict[str, float]]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        p: dict[str, float] = {"r": rng.random(), "phase": rng.random() * math.tau, "spin": rng.uniform(-8, 8),
                               "size": rng.uniform(0.6, 1.4), "c": rng.random()}
        if kind == "confetti" and burst:
            ang = math.radians(-90 + rng.uniform(-spread / 2, spread / 2))
            v = rng.uniform(0.6, 1.25) * speed * H * 1.3
            p.update(x=burst[0], y=burst[1], vx=math.cos(ang) * v, vy=math.sin(ang) * v, t0=rng.uniform(0, 0.12))
        elif kind in ("confetti", "snow", "rain", "hearts"):
            fall = {"confetti": 0.35, "snow": 0.12, "rain": 1.6, "hearts": 0.18}[kind] * speed * H
            travel = duration * fall * 1.3 + H * 0.05
            top = -travel if kind == "confetti" else -travel + H  # confetti rains in; snow/rain already fill the frame
            p.update(x=rng.uniform(-0.05, 1.05) * W, y=rng.uniform(top - (H if kind != "confetti" else 0), 0 if kind == "confetti" else H),
                     vx=rng.uniform(-0.03, 0.03) * W, vy=fall * rng.uniform(0.7, 1.3), t0=0)
        elif kind in ("bubbles", "embers"):
            rise = (0.12 if kind == "bubbles" else 0.22) * speed * H
            p.update(x=rng.uniform(0, 1) * W, y=rng.uniform(0, H + duration * rise * 1.4),
                     vx=rng.uniform(-0.02, 0.02) * W, vy=-rise * rng.uniform(0.6, 1.4), t0=0)
        else:  # sparkles
            p.update(x=rng.uniform(0, 1) * W, y=rng.uniform(0, 1) * H, vx=0, vy=0, t0=rng.uniform(0, max(0.1, duration)))
        out.append(p)
    return out


def _particles(layer: dict[str, Any], st: dict[str, Any], resolve) -> Image.Image:
    W, H = int(st["_W"]), int(st["_H"])
    kind = layer.get("kind", "confetti")
    if kind not in PARTICLE_KINDS:
        raise MediaError(f"Unknown particles kind {kind!r}. Options: {', '.join(PARTICLE_KINDS)}")
    count = int(layer.get("count", 150))
    if not 1 <= count <= 3000:
        raise MediaError("particles count must be 1-3000")
    colors = [_col(c) for c in (layer.get("colors") or DEFAULT_COLORS[kind])]
    origin = layer.get("origin")
    burst = (M._rel(origin[0], W), M._rel(origin[1], H)) if (origin and kind == "confetti") else None
    end = layer.get("end")
    dur = float(end) - float(layer.get("start", 0)) if end is not None else 10.0
    ps = _particle_seed(kind, count, int(layer.get("seed", 1)), W, H, burst, float(layer.get("spread", 120)),
                        float(layer.get("speed", 1.0)), dur)
    t = float(st["_local_t"])
    size = _num(st, "size", min(W, H) / 90)
    gravity = float(layer.get("gravity", 1.0)) * H * 1.4
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for p in ps:
        tt = t - p["t0"]
        if tt < 0:
            continue
        col = colors[int(p["c"] * len(colors)) % len(colors)]
        s = size * p["size"]
        if kind == "confetti" and burst:
            drag = math.exp(-1.6 * tt)
            x = p["x"] + p["vx"] * (1 - drag) / 1.6 + math.sin(tt * 3 + p["phase"]) * s * 2
            y = p["y"] + p["vy"] * (1 - drag) / 1.6 + 0.5 * gravity * 0.35 * tt * tt
            fade = max(0.0, min(1.0, (dur - t) / 0.6)) if end is not None else 1.0
        else:
            x = p["x"] + p["vx"] * tt + (math.sin(tt * 1.5 + p["phase"]) * s * 3 if kind != "rain" else 0)
            y = p["y"] + p["vy"] * tt
            fade = 1.0
        if not (-50 < x < W + 50 and -50 < y < H + 50):
            continue
        a = int(col[3] * fade)
        c = (col[0], col[1], col[2], a)
        if kind == "confetti":
            ang = tt * p["spin"] + p["phase"]
            flip = abs(math.cos(tt * p["spin"] * 0.7 + p["phase"]))
            w2, h2 = s * 1.6, s * 0.8 * max(0.15, flip)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = [(x + dx * ca - dy * sa, y + dx * sa + dy * ca) for dx, dy in ((-w2, -h2), (w2, -h2), (w2, h2), (-w2, h2))]
            d.polygon(pts, fill=c)
        elif kind == "snow":
            d.ellipse((x - s, y - s, x + s, y + s), fill=c)
        elif kind == "rain":
            d.line([(x, y), (x + p["vx"] * 0.02, y + s * 6)], fill=c, width=max(1, int(s / 3)))
        elif kind == "bubbles":
            r = s * 2.2
            d.ellipse((x - r, y - r, x + r, y + r), outline=c, width=max(1, int(s / 3)))
        elif kind == "embers":
            flick = 0.5 + 0.5 * math.sin(tt * 9 + p["phase"])
            r = s * (0.5 + 0.5 * flick)
            d.ellipse((x - r, y - r, x + r, y + r), fill=(c[0], c[1], c[2], int(c[3] * (0.4 + 0.6 * flick))))
        elif kind == "hearts":
            r = s * 1.4
            d.ellipse((x - r, y - r, x, y), fill=c)
            d.ellipse((x, y - r, x + r, y), fill=c)
            d.polygon([(x - r, y - r / 2), (x + r, y - r / 2), (x, y + r * 1.1)], fill=c)
        else:  # sparkles twinkle in and out
            life = 0.9
            k = ((tt % (life * 2.2)) / life)
            if k > 1:
                continue
            g = math.sin(k * math.pi)
            r = s * 2.4 * g
            d.polygon(polygon_points(x, y, r, r, 4, True, 0.22, -90), fill=(c[0], c[1], c[2], int(c[3] * g)))
    if kind in ("sparkles", "embers"):
        glow = im.filter(ImageFilter.GaussianBlur(size * 1.2))
        im = Image.alpha_composite(glow, im)
    return im


# ------------------------------------------------------------------ layer effects

def apply_effects(sprite: Image.Image, layer: dict[str, Any]) -> tuple[Image.Image, int]:
    """Add drop_shadow / glow to a transformed sprite. Returns (sprite, padding added on each side)."""
    sh, gl = layer.get("drop_shadow"), layer.get("glow")
    if not sh and not gl:
        return sprite, 0
    sh = {} if sh is True else sh
    gl = {} if gl is True else gl
    pad = 0
    if sh:
        off = sh.get("offset", [8, 8])
        pad = max(pad, int(float(sh.get("blur", 10)) * 2.5 + max(abs(float(off[0])), abs(float(off[1]))) + 2))
    if gl:
        pad = max(pad, int(float(gl.get("radius", 18)) * 2.5 + 2))
    big = Image.new("RGBA", (sprite.width + pad * 2, sprite.height + pad * 2), (0, 0, 0, 0))
    alpha = Image.new("L", big.size, 0)
    alpha.paste(sprite.getchannel("A"), (pad, pad))
    out = Image.new("RGBA", big.size, (0, 0, 0, 0))
    if gl:
        col = _col(gl.get("color", "white"))
        a = alpha.filter(ImageFilter.GaussianBlur(float(gl.get("radius", 18))))
        arr = np.clip(np.asarray(a, np.float32) * float(gl.get("strength", 2)) * col[3] / 255, 0, 255).astype(np.uint8)
        layer_im = Image.new("RGBA", big.size, col[:3] + (255,))
        layer_im.putalpha(Image.fromarray(arr, "L"))
        out = Image.alpha_composite(out, layer_im)
    if sh:
        col = _col(sh.get("color", [0, 0, 0, 160]))
        off = sh.get("offset", [8, 8])
        shifted = Image.new("L", big.size, 0)
        shifted.paste(alpha, (int(float(off[0])), int(float(off[1]))))
        a = shifted.filter(ImageFilter.GaussianBlur(float(sh.get("blur", 10))))
        arr = (np.asarray(a, np.float32) * col[3] / 255).astype(np.uint8)
        layer_im = Image.new("RGBA", big.size, col[:3] + (255,))
        layer_im.putalpha(Image.fromarray(arr, "L"))
        out = Image.alpha_composite(out, layer_im)
    big.paste(sprite, (pad, pad))
    return Image.alpha_composite(out, big), pad


M.EXTRA_LAYERS.update({"counter": _counter, "polygon": _polygon, "ring": _ring, "arrow": _arrow, "path": _path,
                       "particles": _particles})
M.ANIMATABLE.update({"value", "progress", "length", "head_size"})


# ------------------------------------------------------------------ templates

def _ctx(p: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Any, float, Any, float, int, int]:
    W, H = int(p.get("width", 1920)), int(p.get("height", 1080))
    style = M.STYLES.get(p.get("style", "dark"), M.STYLES["dark"])
    accent = p.get("accent", style["accent"])
    dur = float(p.get("duration", 4))
    s = min(W, H) / 1080
    base = {"width": W, "height": H, "fps": int(p.get("fps", 30)), "duration": dur,
            "background": p.get("background", style["bg"])}
    if p.get("video"):
        base["background"] = {"video": p["video"]}
    return base, style, accent, dur, p.get("font"), s, W, H


def t_stat_counter(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    stats = p.get("stats") or [{"value": p.get("value", 12500), "label": p.get("label", "happy customers"),
                                "prefix": p.get("prefix", ""), "suffix": p.get("suffix", "+")}]
    n = len(stats)
    layers = []
    for k, st in enumerate(stats):
        cx = f"{(k + 0.5) / n * 100:.2f}%"
        delay = 0.15 * k
        layers.append({"type": "counter", "from": st.get("from", 0), "to": st["value"], "decimals": st.get("decimals", 0),
                       "prefix": st.get("prefix", ""), "suffix": st.get("suffix", ""), "count_duration": min(2.2, dur * 0.6),
                       "x": cx, "y": "44%", "size": int((150 if n == 1 else 110) * s), "bold": True, "font": font,
                       "color": accent, "start": delay, "end": dur, "in": {"preset": "pop", "duration": 0.5},
                       "out": {"preset": "fade", "duration": 0.4}, "glow": {"color": accent, "radius": 22 * s, "strength": 0.9}})
        layers.append({"type": "text", "text": st.get("label", ""), "x": cx, "y": "60%", "size": int(46 * s), "font": font,
                       "color": style["sub"], "start": delay + 0.4, "end": dur, "max_width": int(W / n * 0.85),
                       "in": {"preset": "slide_up", "duration": 0.5}, "out": {"preset": "fade", "duration": 0.4}})
    return {**base, "layers": layers}


def t_subscribe(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    bw, bh = int(560 * s), int(130 * s)
    label = p.get("button", "SUBSCRIBE")
    done = p.get("done_label", "SUBSCRIBED ✓" if label.upper() == "SUBSCRIBE" else label)
    click = min(1.6, dur * 0.45)
    layers = [
        {"type": "rect", "x": "50%", "y": "55%", "width": bw, "height": bh, "radius": bh // 2, "color": accent,
         "end": dur, "in": {"preset": "pop", "duration": 0.5}, "out": {"preset": "fade", "duration": 0.4},
         "animate": {"color": [{"t": click, "v": accent}, {"t": click + 0.15, "v": "#555566", "ease": "linear"}],
                     "scale": [{"t": click - 0.05, "v": 1}, {"t": click + 0.05, "v": 0.92}, {"t": click + 0.3, "v": 1, "ease": "back_out"}]},
         "drop_shadow": {"offset": [0, int(10 * s)], "blur": 18 * s}},
        {"type": "text", "text": label, "x": "50%", "y": "55%", "size": int(56 * s), "bold": True, "font": font,
         "color": "white", "start": 0.1, "end": click + 0.1, "in": {"preset": "pop", "duration": 0.5}},
        {"type": "text", "text": done, "x": "50%", "y": "55%", "size": int(50 * s), "bold": True, "font": font,
         "color": "white", "start": click + 0.1, "end": dur, "in": {"preset": "pop", "duration": 0.3},
         "out": {"preset": "fade", "duration": 0.4}},
        # cursor: arrow pointing up-left moving in to click
        {"type": "polygon", "sides": 3, "width": int(60 * s), "height": int(70 * s), "color": "white",
         "stroke_color": "black", "stroke_width": 3, "rotation": -30, "start": 0.4, "end": dur,
         "animate": {"x": [{"t": 0, "v": W * 0.5 + bw * 0.9}, {"t": click - 0.4, "v": W * 0.5 + bw * 0.25, "ease": "ease_in_out"}],
                     "y": [{"t": 0, "v": H * 0.55 + bh * 1.8}, {"t": click - 0.4, "v": H * 0.55 + bh * 0.25, "ease": "ease_in_out"}],
                     "scale": [{"t": click - 0.45, "v": 1}, {"t": click - 0.35, "v": 0.85}, {"t": click - 0.2, "v": 1}]},
         "in": {"preset": "fade", "duration": 0.3}, "out": {"preset": "fade", "duration": 0.3}},
        {"type": "ring", "x": W * 0.5 + bw * 0.25, "y": H * 0.55 + bh * 0.1, "width": int(60 * s), "stroke_width": 4 * s,
         "color": "white", "track_color": None, "start": click, "end": click + 0.5,
         "animate": {"scale": [{"t": 0, "v": 0.3}, {"t": 0.5, "v": 2.2, "ease": "ease_out"}],
                     "opacity": [{"t": 0, "v": 1}, {"t": 0.5, "v": 0}]}},
    ]
    if p.get("title"):
        layers.insert(0, {"type": "text", "text": p["title"], "x": "50%", "y": "33%", "size": int(80 * s), "bold": True,
                          "font": font, "color": style["fg"], "end": dur, "in": {"preset": "slide_up", "duration": 0.6},
                          "out": {"preset": "fade", "duration": 0.4}})
    return {**base, "layers": layers}


def t_progress(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    target = float(p.get("value", 100))
    kind = p.get("kind", "ring")
    fill_t = min(dur * 0.7, 2.5)
    layers: list[dict[str, Any]] = []
    if kind == "bar":
        bw, bh = int(W * 0.6), int(36 * s)
        layers += [
            {"type": "rect", "x": "50%", "y": "55%", "width": bw, "height": bh, "radius": bh // 2, "color": [255, 255, 255, 40],
             "end": dur, "in": {"preset": "fade", "duration": 0.3}},
            {"type": "rect", "anchor_point": "left", "x": int(W * 0.2), "y": "55%", "width": bw, "height": bh, "radius": bh // 2,
             "color": accent, "end": dur,
             "animate": {"scale_x": [{"t": 0.2, "v": 0.001}, {"t": 0.2 + fill_t, "v": max(0.001, target / 100), "ease": "ease_in_out"}]}},
        ]
        cy = "42%"
    else:
        layers.append({"type": "ring", "x": "50%", "y": "50%", "width": int(440 * s), "stroke_width": int(34 * s),
                       "color": accent, "end": dur, "in": {"preset": "fade", "duration": 0.3},
                       "animate": {"progress": [{"t": 0.2, "v": 0}, {"t": 0.2 + fill_t, "v": target / 100, "ease": "ease_in_out"}]},
                       "glow": {"color": accent, "radius": 16 * s, "strength": 0.8}})
        cy = "50%"
    layers.append({"type": "counter", "from": 0, "to": target, "suffix": "%", "count_duration": fill_t, "ease": "ease_in_out",
                   "x": "50%", "y": cy, "size": int(110 * s), "bold": True, "font": font, "color": style["fg"],
                   "start": 0.2, "end": dur})
    if p.get("label"):
        layers.append({"type": "text", "text": p["label"], "x": "50%", "y": "80%" if kind != "bar" else "68%",
                       "size": int(48 * s), "font": font, "color": style["sub"], "start": 0.5, "end": dur,
                       "in": {"preset": "fade", "duration": 0.5}})
    return {**base, "layers": layers}


def t_callout(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    tx, ty = M._rel(p.get("target_x", "65%"), W), M._rel(p.get("target_y", "40%"), H)
    lx, ly = M._rel(p.get("label_x", "25%"), W), M._rel(p.get("label_y", "70%"), H)
    ang = math.degrees(math.atan2(ty - ly, tx - lx))
    gap = 70 * s
    sx, sy = lx + math.cos(math.radians(ang)) * gap, ly + math.sin(math.radians(ang)) * gap
    L = max(20.0, math.dist((sx, sy), (tx, ty)) - 55 * s)
    layers = [
        {"type": "ellipse", "x": tx, "y": ty, "width": int(90 * s), "height": int(90 * s), "color": None,
         "stroke_color": accent, "stroke_width": int(6 * s), "start": 0.6, "end": dur, "in": {"preset": "pop", "duration": 0.4},
         "animate": {"scale": [{"t": 0.4, "v": 1}, {"t": 0.9, "v": 1.15}, {"t": 1.4, "v": 1}, {"t": 1.9, "v": 1.15}, {"t": 2.4, "v": 1}]},
         "out": {"preset": "fade", "duration": 0.3}},
        {"type": "arrow", "from": [sx, sy], "to": [sx + math.cos(math.radians(ang)) * L, sy + math.sin(math.radians(ang)) * L],
         "stroke_width": 8 * s,
         "head_size": 34 * s, "color": accent, "start": 0.2, "end": dur,
         "animate": {"progress": [{"t": 0, "v": 0}, {"t": 0.5, "v": 1, "ease": "ease_out"}]}, "out": {"preset": "fade", "duration": 0.3}},
        {"type": "text", "text": p.get("text", "Look here!"), "x": min(max(lx, W * 0.2), W * 0.8), "y": ly,
         "size": int(56 * s), "bold": True, "font": font, "color": "white", "background": [0, 0, 0, 170],
         "background_padding": int(20 * s), "max_width": int(W * 0.36), "end": dur, "in": {"preset": "pop", "duration": 0.4},
         "out": {"preset": "fade", "duration": 0.3}},
    ]
    if not p.get("video") and not p.get("background"):
        base["transparent"] = bool(p.get("transparent", True))
    return {**base, "layers": layers}


def t_glitch_title(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    text = p.get("title", "GLITCH")
    size = int(p.get("size", 170) * s)
    rng = random.Random(int(p.get("seed", 3)))

    def jitter(amp: float) -> list[dict[str, Any]]:
        keys, t = [], 0.0
        while t < dur:
            burst = rng.random() < 0.35
            keys.append({"t": round(t, 3), "v": rng.uniform(-amp, amp) * (1 if burst else 0.08), "ease": "step"})
            t += rng.uniform(0.06, 0.25)
        return keys

    common = {"text": text, "x": "50%", "y": "50%", "size": size, "bold": True, "font": font, "end": dur,
              "out": {"preset": "fade", "duration": 0.3}}
    layers = [
        {**common, "color": [255, 0, 80, 200], "blend_mode": "screen", "animate": {"x": [{**k, "v": W / 2 + k["v"]} for k in jitter(26 * s)]}},
        {**common, "color": [0, 230, 255, 200], "blend_mode": "screen", "animate": {"x": [{**k, "v": W / 2 + k["v"]} for k in jitter(26 * s)]}},
        {**common, "color": style["fg"], "animate": {"x": [{**k, "v": W / 2 + k["v"] * 0.3} for k in jitter(10 * s)]},
         "in": {"preset": "fade", "duration": 0.15}},
    ]
    for k in range(int(p.get("bars", 6))):
        t0 = rng.uniform(0, max(0.1, dur - 0.3))
        layers.append({"type": "rect", "x": f"{rng.uniform(20, 80):.0f}%", "y": f"{rng.uniform(35, 65):.0f}%",
                       "width": int(rng.uniform(0.2, 0.6) * W), "height": int(rng.uniform(4, 18) * s),
                       "color": rng.choice([accent, style["fg"], "#00e6ff"]), "start": t0, "end": t0 + rng.uniform(0.05, 0.15),
                       "blend_mode": "screen"})
    if p.get("subtitle"):
        layers.append({"type": "text", "text": p["subtitle"], "x": "50%", "y": "66%", "size": int(46 * s), "font": font,
                       "color": style["sub"], "start": 0.6, "end": dur, "in": {"preset": "typewriter", "duration": 0.8}})
    return {**base, "layers": layers}


def t_celebration(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    layers = [
        {"type": "particles", "kind": "confetti", "count": int(p.get("count", 260)), "origin": ["50%", "85%"],
         "spread": 150, "speed": 1.25, "start": 0.15, "end": dur, "seed": int(p.get("seed", 1))},
        {"type": "particles", "kind": "confetti", "count": int(p.get("count", 260)) // 2, "start": 0.8, "end": dur,
         "seed": int(p.get("seed", 1)) + 7},
        {"type": "text", "text": p.get("title", "Congratulations!"), "x": "50%", "y": "45%", "size": int(130 * s),
         "bold": True, "font": font, "color": style["fg"], "end": dur, "max_width": int(W * 0.85),
         "in": {"preset": "pop", "duration": 0.6}, "out": {"preset": "fade", "duration": 0.4},
         "drop_shadow": {"offset": [0, int(8 * s)], "blur": 16 * s, "color": [0, 0, 0, 140]}},
    ]
    if p.get("subtitle"):
        layers.append({"type": "text", "text": p["subtitle"], "x": "50%", "y": "60%", "size": int(56 * s), "font": font,
                       "color": accent, "start": 0.5, "end": dur, "in": {"preset": "slide_up", "duration": 0.5},
                       "out": {"preset": "fade", "duration": 0.4}})
    return {**base, "layers": layers}


def t_news_ticker(p: dict[str, Any]) -> dict[str, Any]:
    base, style, accent, dur, font, s, W, H = _ctx(p)
    items = p.get("items") or [p.get("text", "Breaking: AI edits videos now")]
    sep = "   •   "
    text = sep.join(items) + sep
    bar_h = int(90 * s)
    y = H - bar_h // 2 - int(40 * s)
    size = int(44 * s)
    # estimate text width to scroll it fully across
    from . import image_ops as I

    tw = I.render_text_image(I.Text(text=text, size=size, font=font, bold=False)).width
    label = p.get("label", "BREAKING")
    lw = int(I.render_text_image(I.Text(text=label, size=size, font=font, bold=True)).width + 60 * s)
    speed = float(p.get("speed", 220)) * s
    layers = [
        {"type": "rect", "anchor_point": "left", "x": 0, "y": y, "width": W, "height": bar_h, "color": [10, 10, 16, 230],
         "end": dur, "in": {"preset": "wipe", "duration": 0.4}},
        {"type": "text", "anchor_point": "left", "text": text, "x": W, "y": y, "size": size, "font": font,
         "color": "white", "end": dur, "animate": {"x": [{"t": 0, "v": W}, {"t": dur, "v": W - speed * dur, "ease": "linear"}]}},
        {"type": "rect", "anchor_point": "left", "x": 0, "y": y, "width": lw, "height": bar_h, "color": accent, "end": dur,
         "in": {"preset": "slide_right", "duration": 0.4}},
        {"type": "text", "anchor_point": "left", "text": label, "x": int(30 * s), "y": y, "size": size, "bold": True,
         "font": font, "color": "white", "end": dur, "in": {"preset": "slide_right", "duration": 0.4}},
    ]
    if tw < W:  # a short message: repeat so the bar never looks empty
        layers[1]["text"] = text * (int(W * 2 / max(1, tw)) + 1)
    if not p.get("video") and not p.get("background"):
        base["transparent"] = bool(p.get("transparent", True))
    return {**base, "layers": layers}


def _parse_srt_words(text: str) -> list[tuple[float, float, str]]:
    import re

    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", block)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        lines = block.splitlines()
        idx = next(i for i, l in enumerate(lines) if "-->" in l)
        line = " ".join(l.strip() for l in lines[idx + 1:]).strip()
        words = line.split()
        for k, w in enumerate(words):
            out.append((a + (b - a) * k / len(words), a + (b - a) * (k + 1) / len(words), w))
    return out


def t_word_captions(p: dict[str, Any]) -> dict[str, Any]:
    """TikTok-style captions: a few words at a time, the spoken word highlighted."""
    base, style, accent, dur, font, s, W, H = _ctx(p)
    if p.get("words"):
        words = [(float(w["start"]), float(w["end"]), str(w["word"])) for w in p["words"] if str(w.get("word", "")).strip()]
        if not words:
            raise MediaError("words list is empty")
    elif p.get("srt"):
        srt_path = p["srt"]
        resolver = p.get("_resolve")
        txt = (resolver(srt_path) if resolver else __import__("pathlib").Path(srt_path)).read_text(encoding="utf-8", errors="replace")
        words = _parse_srt_words(txt)
        if not words:
            raise MediaError("No subtitles found in that SRT file")
    else:
        toks = str(p.get("text", "Captions that pop word by word")).split()
        wps = float(p.get("words_per_second", 2.6))
        start = float(p.get("start", 0.2))
        words = [(start + k / wps, start + (k + 1) / wps, w) for k, w in enumerate(toks)]
    if "duration" not in p:
        base["duration"] = dur = max(dur, words[-1][1] + 0.4)
    group = max(1, int(p.get("words_per_line", 3)))
    size = int(p.get("size", 86) * s)
    y = p.get("y", "78%")
    upper = bool(p.get("uppercase", True))
    layers = []
    from . import image_ops as I

    space = I.render_text_image(I.Text(text="a a", size=size, font=font, bold=True, stroke_width=int(6 * s))).width - \
        I.render_text_image(I.Text(text="aa", size=size, font=font, bold=True, stroke_width=int(6 * s))).width
    for g0 in range(0, len(words), group):
        chunk = words[g0:g0 + group]
        c_start, c_end = chunk[0][0], chunk[-1][1]
        if g0 + group < len(words):
            c_end = min(c_end + 0.25, words[g0 + group][0])
        labels = [w.upper() if upper else w for _, _, w in chunk]
        widths = [I.render_text_image(I.Text(text=w, size=size, font=font, bold=True, stroke_width=int(6 * s))).width for w in labels]
        total = sum(widths) + space * (len(widths) - 1)
        if total > W * 0.92:
            size_scale = W * 0.92 / total
        else:
            size_scale = 1.0
        x = W / 2 - total * size_scale / 2
        for (a, b, _), w, lab in zip(chunk, widths, labels):
            cx = x + w * size_scale / 2
            common = {"type": "text", "text": lab, "x": cx, "y": y, "size": int(size * size_scale), "bold": True,
                      "font": font, "stroke_width": int(6 * s), "stroke_color": "black"}
            layers.append({**common, "color": "white", "start": c_start, "end": c_end,
                           "in": {"preset": "pop", "duration": 0.18} if a == c_start else None})
            layers.append({**common, "color": p.get("highlight", accent if accent else "#ffd93d"), "start": a,
                           "end": min(b, c_end), "animate": {"scale": [{"t": 0, "v": 1.18}, {"t": 0.12, "v": 1.08, "ease": "ease_out"}]}})
            x += (w + space) * size_scale
    if not p.get("video") and not p.get("background"):
        base["transparent"] = bool(p.get("transparent", True))
    return {**base, "layers": layers}


def t_shape_burst(p: dict[str, Any]) -> dict[str, Any]:
    """Logo/title sting: rings and stars burst out behind a word."""
    base, style, accent, dur, font, s, W, H = _ctx(p)
    layers: list[dict[str, Any]] = []
    for k in range(3):
        layers.append({"type": "ring", "x": "50%", "y": "50%", "width": int(300 * s), "stroke_width": int(10 * s),
                       "color": [accent, style["fg"], style["sub"]][k], "track_color": None, "start": 0.1 * k,
                       "end": 0.1 * k + 1.0, "animate": {"scale": [{"t": 0, "v": 0.2}, {"t": 1.0, "v": 3.0 + k, "ease": "expo_out"}],
                                                         "opacity": [{"t": 0.3, "v": 1}, {"t": 1.0, "v": 0}]}})
    rng = random.Random(int(p.get("seed", 2)))
    for k in range(int(p.get("stars", 10))):
        ang = 2 * math.pi * k / int(p.get("stars", 10)) + rng.uniform(-0.2, 0.2)
        dist = rng.uniform(0.25, 0.42) * min(W, H)
        layers.append({"type": "polygon", "star": True, "sides": 5, "width": int(rng.uniform(30, 60) * s),
                       "color": rng.choice([accent, style["fg"], style["sub"]]), "start": 0.15, "end": 1.4,
                       "animate": {"x": [{"t": 0, "v": W / 2}, {"t": 0.9, "v": W / 2 + math.cos(ang) * dist, "ease": "expo_out"}],
                                   "y": [{"t": 0, "v": H / 2}, {"t": 0.9, "v": H / 2 + math.sin(ang) * dist, "ease": "expo_out"}],
                                   "rotation": [{"t": 0, "v": 0}, {"t": 1.2, "v": 220}],
                                   "opacity": [{"t": 0.7, "v": 1}, {"t": 1.25, "v": 0}]}})
    if p.get("logo"):
        layers.append({"type": "image", "path": p["logo"], "x": "50%", "y": "50%", "width": int(p.get("logo_width", 380) * s),
                       "start": 0.1, "end": dur, "in": {"preset": "pop", "duration": 0.6}, "out": {"preset": "fade", "duration": 0.4}})
    else:
        layers.append({"type": "text", "text": p.get("title", "BOOM"), "x": "50%", "y": "50%", "size": int(170 * s),
                       "bold": True, "font": font, "color": style["fg"], "start": 0.1, "end": dur,
                       "in": {"preset": "pop", "duration": 0.6}, "out": {"preset": "fade", "duration": 0.4},
                       "glow": {"color": accent, "radius": 24 * s, "strength": 1.2}})
    return {**base, "layers": layers}


EXTRA_TEMPLATES = {
    "stat_counter": t_stat_counter, "subscribe": t_subscribe, "progress": t_progress, "callout": t_callout,
    "glitch_title": t_glitch_title, "celebration": t_celebration, "news_ticker": t_news_ticker,
    "word_captions": t_word_captions, "shape_burst": t_shape_burst,
}
M.TEMPLATES.extend(EXTRA_TEMPLATES)
M.EXTRA_TEMPLATES.update(EXTRA_TEMPLATES)
