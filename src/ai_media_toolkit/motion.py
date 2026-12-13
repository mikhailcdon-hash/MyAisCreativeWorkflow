"""Motion graphics: render keyframed layers from a JSON scene into a video (After Effects-style, no UI).

A scene is plain JSON, so an AI can write it, preview single frames, tweak, and render.

{
  "width": 1920, "height": 1080, "fps": 30, "duration": 5,
  "background": "#101018" | {"gradient": ["#1a1a2e", "#16213e"], "direction": "vertical"}
                | {"image": "bg.jpg"} | {"video": "clip.mp4"},
  "layers": [
    {"type": "text", "text": "HELLO", "x": 960, "y": 540, "size": 140, "color": "white", "bold": true,
     "start": 0, "end": 5, "in": {"preset": "slide_up", "duration": 0.6}, "out": {"preset": "fade", "duration": 0.4},
     "animate": {"rotation": [{"t": 0, "v": -5}, {"t": 1, "v": 0, "ease": "back_out"}]}},
    {"type": "rect", "x": 960, "y": 700, "width": 600, "height": 8, "color": "#ff3d71",
     "animate": {"scale_x": [{"t": 0.2, "v": 0}, {"t": 0.8, "v": 1, "ease": "ease_out"}]}}
  ],
  "audio": "music.mp3"
}

Positions are the layer's anchor point (default: its centre) in pixels; strings like "50%" are relative to the
canvas. Animatable props: x, y, scale, scale_x, scale_y, rotation, opacity, blur, reveal (0-1, typewriter),
color, width, height, radius, size, stroke_width.
"""

from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import image_ops as I
from .core import MediaError, find_tools, parse_color, probe

# ------------------------------------------------------------------ easing

def _bounce(t: float) -> float:
    n, d = 7.5625, 2.75
    if t < 1 / d:
        return n * t * t
    if t < 2 / d:
        t -= 1.5 / d
        return n * t * t + 0.75
    if t < 2.5 / d:
        t -= 2.25 / d
        return n * t * t + 0.9375
    t -= 2.625 / d
    return n * t * t + 0.984375


EASINGS: dict[str, Callable[[float], float]] = {
    "linear": lambda t: t,
    "ease_in": lambda t: t ** 3,
    "ease_out": lambda t: 1 - (1 - t) ** 3,
    "ease_in_out": lambda t: 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2,
    "quad_in": lambda t: t * t,
    "quad_out": lambda t: 1 - (1 - t) ** 2,
    "expo_out": lambda t: 1 if t >= 1 else 1 - 2 ** (-10 * t),
    "expo_in": lambda t: 0 if t <= 0 else 2 ** (10 * t - 10),
    "back_out": lambda t: 1 + 2.70158 * (t - 1) ** 3 + 1.70158 * (t - 1) ** 2,
    "back_in": lambda t: 2.70158 * t ** 3 - 1.70158 * t ** 2,
    "elastic_out": lambda t: 0 if t <= 0 else 1 if t >= 1 else 2 ** (-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi / 3)) + 1,
    "bounce_out": _bounce,
    "step": lambda t: 0.0 if t < 1 else 1.0,
    "smooth": lambda t: t * t * (3 - 2 * t),
}

ANIMATABLE = {"x", "y", "scale", "scale_x", "scale_y", "rotation", "opacity", "blur", "reveal", "color", "width",
              "height", "radius", "size", "stroke_width"}

EXTRA_LAYERS: dict[str, Callable[..., Any]] = {}   # filled by motion_extra
EXTRA_TEMPLATES: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}

IN_PRESETS = ["fade", "slide_up", "slide_down", "slide_left", "slide_right", "pop", "zoom", "zoom_out", "blur_in",
              "typewriter", "spin", "drop", "wipe"]


def _lerp(a: Any, b: Any, f: float) -> Any:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        ca, cb = parse_color(a), parse_color(b)
        return [ca[i] + (cb[i] - ca[i]) * f for i in range(4)]
    return a + (b - a) * f


def _is_color(v: Any) -> bool:
    return not isinstance(v, (int, float))


def eval_keys(keys: list[dict[str, Any]], t: float) -> Any:
    ks = sorted(keys, key=lambda k: k["t"])
    if t <= ks[0]["t"]:
        return ks[0]["v"]
    for a, b in zip(ks, ks[1:]):
        if t <= b["t"]:
            f = (t - a["t"]) / max(1e-9, b["t"] - a["t"])
            ease = EASINGS.get(b.get("ease", a.get("ease_out", "ease_in_out")))
            if ease is None:
                raise MediaError(f"Unknown easing {b.get('ease')!r}. Options: {', '.join(EASINGS)}")
            va, vb = a["v"], b["v"]
            if _is_color(va) or _is_color(vb):
                return _lerp(va, vb, ease(f))
            return va + (vb - va) * ease(f)
    return ks[-1]["v"]


def _rel(v: Any, full: float) -> float:
    if isinstance(v, str) and v.strip().endswith("%"):
        return float(v.strip()[:-1]) / 100 * full
    return float(v)


# ------------------------------------------------------------------ layer evaluation

def layer_state(layer: dict[str, Any], t: float, W: int, H: int, *, index: int = 1,
                fps: float = 30.0) -> Optional[dict[str, Any]]:
    start = float(layer.get("start", 0))
    end = float(layer.get("end", 1e9))
    if t < start or t >= end:
        return None
    lt = t - start
    st = {k: layer[k] for k in layer if k not in ("animate", "in", "out")}
    for prop, keys in (layer.get("animate") or {}).items():
        if prop not in ANIMATABLE:
            raise MediaError(f"Property {prop!r} cannot be animated. Animatable: {', '.join(sorted(ANIMATABLE))}")
        if not keys:
            continue
        if isinstance(keys, str):
            keys = {"expression": keys}
        if isinstance(keys, dict) and "expression" in keys:
            # an After Effects style expression, on top of the keyframes or the plain value if any
            spec = dict(keys)
            full = W if prop in ("x", "width") else H
            if spec.get("keyframes"):
                ks = spec["keyframes"]
                if prop in ("x", "y", "width", "height"):
                    ks = [{**k, "v": _rel(k["v"], full)} for k in ks]
                kfun = (lambda kk: (lambda tt: eval_keys(kk, tt)))(ks)
                base, times = kfun(lt), [float(k["t"]) for k in ks]
            else:
                kfun, times = None, []
                base = layer.get(prop, {"opacity": 1.0, "scale": 1.0, "rotation": 0.0, "x": W / 2, "y": H / 2,
                                        "scale_x": 1.0, "scale_y": 1.0, "blur": 0.0, "reveal": 1.0}.get(prop))
                if prop in ("x", "y", "width", "height") and base is not None:
                    base = _rel(base, full)
            from . import expressions as EX

            st[prop] = EX.evaluate(spec["expression"], lt, base, keys=kfun, key_times=times,
                                   extra={"index": index, "fps": fps, "width": W, "height": H,
                                          "seed": spec.get("seed", index)})
            continue
        if prop in ("x", "y", "width"):
            full = W if prop in ("x", "width") else H
            keys = [{**k, "v": _rel(k["v"], full)} for k in keys]
        elif prop == "height":
            keys = [{**k, "v": _rel(k["v"], H)} for k in keys]
        st[prop] = eval_keys(keys, lt)
    st.setdefault("opacity", 1.0)
    st.setdefault("scale", 1.0)
    st.setdefault("rotation", 0.0)
    st.setdefault("x", W / 2)
    st.setdefault("y", H / 2)
    st["x"], st["y"] = _rel(st["x"], W), _rel(st["y"], H)
    for key, full in (("width", W), ("height", H)):
        if isinstance(st.get(key), str):
            st[key] = _rel(st[key], full)
    dx = dy = 0.0
    smul, omul, extra_blur, reveal_mul, rot_add = 1.0, 1.0, 0.0, 1.0, 0.0
    wipe = 1.0
    dur_total = end - start if end < 1e8 else None
    for which in ("in", "out"):
        spec = layer.get(which)
        if not spec:
            continue
        if isinstance(spec, str):
            spec = {"preset": spec}
        preset = spec.get("preset", "fade")
        if preset not in IN_PRESETS:
            raise MediaError(f"Unknown {which} preset {preset!r}. Options: {', '.join(IN_PRESETS)}")
        d = float(spec.get("duration", 0.5))
        dist = float(spec.get("distance", min(W, H) * 0.08))
        if which == "in":
            raw = min(1.0, lt / d) if d > 0 else 1.0
        else:
            if dur_total is None:
                continue
            raw = min(1.0, (end - t) / d) if d > 0 else 1.0
        e = EASINGS.get(spec.get("ease", "back_out" if preset == "pop" else "ease_out"), EASINGS["ease_out"])(raw)
        inv = 1 - e
        if preset in ("fade", "slide_up", "slide_down", "slide_left", "slide_right", "blur_in", "zoom", "zoom_out", "drop", "spin"):
            omul *= max(0.0, min(1.0, e if preset != "drop" else min(1, raw * 3)))
        if preset == "slide_up":
            dy += dist * inv
        elif preset == "slide_down":
            dy -= dist * inv
        elif preset == "slide_left":
            dx += dist * inv
        elif preset == "slide_right":
            dx -= dist * inv
        elif preset == "drop":
            dy -= dist * 3 * (1 - EASINGS["bounce_out"](raw))
        elif preset == "pop":
            smul *= max(0.0, e)
            omul *= min(1.0, raw * 4)
        elif preset == "zoom":
            smul *= 0.6 + 0.4 * e
        elif preset == "zoom_out":
            smul *= 1.5 - 0.5 * e
        elif preset == "blur_in":
            extra_blur += 18 * inv
        elif preset == "typewriter":
            reveal_mul *= raw
        elif preset == "spin":
            rot_add += 180 * inv
            smul *= max(0.0, e)
        elif preset == "wipe":
            wipe *= e
    st["x"] += dx
    st["y"] += dy
    st["scale"] = float(st["scale"]) * smul
    st["opacity"] = float(st["opacity"]) * omul
    st["blur"] = float(st.get("blur", 0)) + extra_blur
    st["reveal"] = float(st.get("reveal", 1.0)) * reveal_mul
    st["rotation"] = float(st["rotation"]) + rot_add
    st["wipe"] = wipe
    st["_local_t"] = lt
    return st


def _cstr(c: Any) -> Any:
    if isinstance(c, (list, tuple)):
        return [int(round(v)) for v in c]
    return c


@lru_cache(maxsize=256)
def _text_sprite(key: tuple) -> Image.Image:
    params = dict(key)
    return I.render_text_image(I.Text(**params))


class VideoReader:
    """Stream frames of a video at a fixed size/fps (for video backgrounds and video layers)."""

    def __init__(self, path: Path, w: int, h: int, fps: float, loop: bool = True, fit: str = "fill",
                 source_start: float = 0.0, speed: float = 1.0):
        exe = find_tools().ffmpeg
        if not exe:
            raise MediaError("ffmpeg not found")
        if fit not in ("fill", "contain", "fit", "stretch"):
            raise MediaError(f"Unknown fit {fit!r}: use fill (crop to cover), contain (letterbox) or stretch.")
        if fit == "fill":
            vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        elif fit == "stretch":
            vf = f"scale={w}:{h}"
        else:  # transparent bars, so the layer shows what is under it
            vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,format=rgba,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black@0"
        if speed and abs(speed - 1) > 1e-6:
            if speed <= 0:
                raise MediaError("speed must be above 0")
            vf = f"setpts=PTS/{speed}," + vf
        self.cmd = [exe, "-v", "error"] + (["-stream_loop", "-1"] if loop else []) + (
            ["-ss", f"{source_start:.3f}"] if source_start else []) + [
            "-i", str(path), "-vf", f"{vf},fps={fps}", "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
        self.w, self.h = w, h
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.last: Optional[Image.Image] = None

    def next(self) -> Image.Image:
        assert self.proc.stdout is not None
        n = self.w * self.h * 4
        buf = self.proc.stdout.read(n)
        if len(buf) == n:
            self.last = Image.frombytes("RGBA", (self.w, self.h), buf)
        if self.last is None:
            self.last = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 255))
        return self.last

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()


def _layer_sprite(layer: dict[str, Any], st: dict[str, Any], resolve, readers: dict[int, VideoReader], idx: int) -> Optional[Image.Image]:
    typ = layer.get("type", "text")
    if typ == "text":
        txt = str(st.get("text", ""))
        rv = max(0.0, min(1.0, st.get("reveal", 1.0)))
        if rv < 1:
            txt = txt[: int(round(len(txt) * rv))]
        if not txt.strip():
            return None
        keys = {k: st[k] for k in ("font", "bold", "align", "line_spacing", "max_width", "stroke_color",
                                   "shadow", "shadow_color", "shadow_offset", "shadow_blur", "background",
                                   "background_padding", "background_radius") if k in st}
        keys["text"] = txt
        keys["size"] = max(1, int(round(float(st.get("size", 96)))))
        keys["color"] = _cstr(st.get("color", "white"))
        keys["stroke_width"] = int(round(float(st.get("stroke_width", 0))))
        key = tuple(sorted((k, tuple(map(tuple, v)) if isinstance(v, list) and v and isinstance(v[0], list)
                            else (tuple(v) if isinstance(v, list) else v)) for k, v in keys.items()))
        return _text_sprite(key)
    if typ in ("rect", "ellipse", "line"):
        w = max(1, int(round(float(st.get("width", 200)))))
        h = max(1, int(round(float(st.get("height", 200 if typ != "line" else 6)))))
        sw = int(round(float(st.get("stroke_width", 0))))
        im = Image.new("RGBA", (w + sw * 2 + 2, h + sw * 2 + 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        fill = parse_color(_cstr(st.get("color", "white"))) if st.get("color", "white") is not None else None
        outline = parse_color(_cstr(st["stroke_color"])) if st.get("stroke_color") and sw else None
        box = (sw + 1, sw + 1, sw + w, sw + h)
        if typ == "ellipse":
            d.ellipse(box, fill=fill, outline=outline, width=sw)
        else:
            d.rounded_rectangle(box, int(float(st.get("radius", 0))), fill=fill, outline=outline, width=sw)
        if st.get("gradient"):
            g = I.gradient_image(im.width, im.height, st["gradient"], st.get("gradient_direction", "horizontal"))
            g.putalpha(im.getchannel("A"))
            im = g
        return im
    if typ == "image":
        src = resolve(st["path"])
        im = _load_cached_image(str(src))
        if st.get("width") or st.get("height"):
            w = st.get("width")
            h = st.get("height")
            if w and not h:
                h = im.height * float(w) / im.width
            if h and not w:
                w = im.width * float(h) / im.height
            im = im.resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS)
        return im
    if typ == "video":
        if idx not in readers:
            src = resolve(st["path"])
            if st.get("width") or st.get("height"):
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                if not (w and h):
                    info = probe(src)
                    sw, sh = int(info.get("width") or 16), int(info.get("height") or 9)
                    w = w or int(round(h * sw / sh))
                    h = h or int(round(w * sh / sw))
            else:
                w, h = 640, 360
            readers[idx] = VideoReader(src, max(2, w // 2 * 2), max(2, h // 2 * 2), float(st.get("_fps", 30)),
                                       loop=bool(st.get("loop", True)), fit=str(st.get("fit", "fill")),
                                       source_start=float(st.get("source_start", 0) or 0),
                                       speed=float(st.get("speed", 1) or 1))
        return readers[idx].next()
    if typ in EXTRA_LAYERS:
        return EXTRA_LAYERS[typ](layer, st, resolve)
    raise MediaError(f"Unknown layer type {typ!r}. Use text, rect, ellipse, line, image, video, "
                     f"{', '.join(EXTRA_LAYERS)}.")


@lru_cache(maxsize=32)
def _load_cached_image(path: str) -> Image.Image:
    return I.to_rgba(I.load_image(Path(path)))


def _transform(sprite: Image.Image, st: dict[str, Any]) -> Image.Image:
    sx = float(st["scale"]) * float(st.get("scale_x", 1.0))
    sy = float(st["scale"]) * float(st.get("scale_y", 1.0))
    if sx <= 0.001 or sy <= 0.001:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    if st.get("wipe", 1.0) < 1.0:
        w = max(1, int(sprite.width * st["wipe"]))
        mask = Image.new("L", sprite.size, 0)
        mask.paste(255, (0, 0, w, sprite.height))
        sprite = sprite.copy()
        sprite.putalpha(Image.fromarray(np.minimum(np.asarray(sprite.getchannel("A")), np.asarray(mask)), "L"))
    if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
        sprite = sprite.resize((max(1, int(round(sprite.width * sx))), max(1, int(round(sprite.height * sy)))), Image.BICUBIC)
    if st.get("rotation"):
        sprite = sprite.rotate(-float(st["rotation"]), resample=Image.BICUBIC, expand=True)
    if st.get("blur", 0) > 0.2:
        pad = int(st["blur"] * 2)
        big = Image.new("RGBA", (sprite.width + pad * 2, sprite.height + pad * 2), (0, 0, 0, 0))
        big.paste(sprite, (pad, pad))
        sprite = big.filter(ImageFilter.GaussianBlur(st["blur"]))
    op = max(0.0, min(1.0, float(st["opacity"])))
    if op < 1:
        a = np.asarray(sprite.getchannel("A"), np.float32) * op
        sprite = sprite.copy()
        sprite.putalpha(Image.fromarray(a.astype(np.uint8), "L"))
    return sprite


def _background(scene: dict[str, Any], W: int, H: int, resolve, readers: dict) -> Callable[[], Image.Image]:
    bg = scene.get("background", "#000000")
    if scene.get("transparent"):
        return lambda: Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if isinstance(bg, dict):
        if "gradient" in bg:
            g = I.gradient_image(W, H, bg["gradient"], bg.get("direction", "vertical"))
            return lambda: g.copy()
        if "image" in bg:
            im = I.ImageOps.fit(I.load_image(resolve(bg["image"])).convert("RGBA"), (W, H), Image.LANCZOS)
            return lambda: im.copy()
        if "video" in bg:
            r = VideoReader(resolve(bg["video"]), W, H, float(scene.get("fps", 30)), loop=True)
            readers[-1] = r
            return lambda: r.next().copy()
        raise MediaError("background object needs 'gradient', 'image' or 'video'")
    col = parse_color(bg)
    base = Image.new("RGBA", (W, H), col)
    return lambda: base.copy()


ANCHOR_POINTS = {"center": (0.5, 0.5), "top_left": (0, 0), "top": (0.5, 0), "top_right": (1, 0), "left": (0, 0.5),
                 "right": (1, 0.5), "bottom_left": (0, 1), "bottom": (0.5, 1), "bottom_right": (1, 1)}


MATTE_MODES = ("alpha", "alpha_inverted", "luma", "luma_inverted")


def _layer_effects(sprite: Image.Image, ops: Any, lt: float, resolve) -> Image.Image:
    """Run photo operations on a layer (keyframes allowed on any number), keeping its transparency."""
    from . import frame_engine as FE

    if not isinstance(ops, list):
        raise MediaError("A layer's operations must be a list of photo ops, e.g. [{'op': 'blur', 'radius': 4}]")
    im = I.to_rgba(sprite)
    alpha = im.getchannel("A")
    for op in FE.at_time(ops, lt):
        im = I.to_rgba(I.apply_op(im, op, resolve))
    if im.size == sprite.size and alpha.getextrema() != (255, 255):
        # keep the layer's own shape unless an op deliberately changed transparency
        a = np.minimum(np.asarray(im.getchannel("A")), np.asarray(alpha))
        im.putalpha(Image.fromarray(a, "L"))
    return im


def _layer_mask(sprite: Image.Image, spec: Any, lt: float, resolve) -> Image.Image:
    """Cut a layer with masks drawn in the layer's own coordinates (px or '%' of the layer), like After Effects
    layer masks; keyframes allowed on any number."""
    from . import frame_engine as FE
    from . import image_extra as IX

    masks = FE._masks(FE.at_time(spec, lt))
    im = I.to_rgba(sprite)
    m = IX.combine_masks(im, masks, resolve)
    a = (np.asarray(im.getchannel("A"), np.float32) * np.clip(m, 0, 1)).astype(np.uint8)
    im = im.copy()
    im.putalpha(Image.fromarray(a, "L"))
    return im


def _matte_alpha(placed: Optional[tuple[Image.Image, int, int]], W: int, H: int, matte: dict[str, Any]) -> np.ndarray:
    mode = matte.get("mode", "alpha")
    if placed is None:
        a = np.zeros((H, W), np.float32)
    else:
        sprite, x, y = placed
        full = I.composite_layer(Image.new("RGBA", (W, H), (0, 0, 0, 0)), sprite, x, y)
        arr = np.asarray(full, np.float32) / 255.0
        a = arr[..., 3]
        if mode.startswith("luma"):
            a = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * a
    if mode.endswith("inverted"):
        a = 1.0 - a
    return a


class Renderer:
    def __init__(self, scene: dict[str, Any], resolve):
        self.scene = scene
        self.W = int(scene.get("width", 1920)) // 2 * 2
        self.H = int(scene.get("height", 1080)) // 2 * 2
        self.fps = float(scene.get("fps", 30))
        self.resolve = resolve
        self.readers: dict[int, VideoReader] = {}
        layers = scene.get("layers", [])
        if not isinstance(layers, list):
            raise MediaError("scene.layers must be a list")
        self.layers = layers
        ends = [float(L.get("end", 0)) for L in layers if L.get("end") is not None]
        self.duration = float(scene.get("duration") or (max(ends) if ends else 5))
        self.bg = _background(scene, self.W, self.H, resolve, self.readers)
        names = {str(L.get("name")): i for i, L in enumerate(layers) if isinstance(L, dict) and L.get("name") is not None}
        self.matte_of: dict[int, int] = {}
        for i, L in enumerate(layers):
            m = L.get("matte") if isinstance(L, dict) else None
            if not m:
                continue
            if isinstance(m, (str, int)):
                m = {"layer": m}
                L["matte"] = m
            ref = m.get("layer")
            j = names.get(str(ref)) if not isinstance(ref, int) else ref
            if j is None or not (0 <= j < len(layers)) or j == i:
                raise MediaError(f"Layer {i + 1}: matte layer {ref!r} not found. Give another layer's name (or index).")
            if m.get("mode", "alpha") not in MATTE_MODES:
                raise MediaError(f"Unknown matte mode {m.get('mode')!r}. Options: {', '.join(MATTE_MODES)}")
            self.matte_of[i] = j
        self.matte_sources = set(self.matte_of.values())

    def _placed(self, k: int, layer: dict[str, Any], t: float) -> Optional[tuple[Image.Image, int, int]]:
        """The layer's finished sprite (effects, mask, transform, shadow) and where it goes, or None."""
        st = layer_state(layer, t, self.W, self.H, index=k + 1, fps=self.fps)
        if st is None:
            return None
        st["_fps"] = self.fps
        st["_W"], st["_H"] = self.W, self.H
        sprite = _layer_sprite(layer, st, self.resolve, self.readers, k)
        if sprite is None or st["opacity"] <= 0.001:
            return None
        lt = float(st.get("_local_t", 0.0))
        if layer.get("operations") or layer.get("effects"):
            sprite = _layer_effects(sprite, layer.get("operations") or layer.get("effects"), lt, self.resolve)
        if layer.get("mask"):
            sprite = _layer_mask(sprite, layer["mask"], lt, self.resolve)
        sprite = _transform(sprite, st)
        ax, ay = ANCHOR_POINTS.get(str(st.get("anchor_point", "center")), (0.5, 0.5))
        x = int(round(st["x"] - sprite.width * ax))
        y = int(round(st["y"] - sprite.height * ay))
        if layer.get("drop_shadow") or layer.get("glow"):
            from .motion_extra import apply_effects

            sprite, pad = apply_effects(sprite, layer)
            x, y = x - pad, y - pad
        return sprite, x, y

    def frame(self, t: float) -> Image.Image:
        canvas = self.bg()
        placed = {k: self._placed(k, layer, t) for k, layer in enumerate(self.layers)}
        for k, layer in enumerate(self.layers):
            if k in self.matte_sources:
                continue  # a layer used as a track matte is not drawn itself
            p = placed[k]
            if p is None:
                continue
            sprite, x, y = p
            matte = layer.get("matte")
            if matte:
                mk = self.matte_of[k]
                full = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
                full = I.composite_layer(full, sprite, x, y)
                full.putalpha(Image.fromarray((np.asarray(full.getchannel("A"), np.float32)
                                               * _matte_alpha(placed[mk], self.W, self.H, matte)).astype(np.uint8), "L"))
                sprite, x, y = full, 0, 0
            canvas = I.composite_layer(canvas, sprite, x, y, layer.get("blend_mode", "normal"), 1.0)
        return canvas

    def close(self) -> None:
        for r in self.readers.values():
            r.close()


def render_frame(scene: dict[str, Any], t: float, resolve) -> Image.Image:
    r = Renderer(scene, resolve)
    try:
        if r.readers:  # advance streaming readers to time t
            for _ in range(int(t * r.fps)):
                for rd in r.readers.values():
                    rd.next()
        return r.frame(t)
    finally:
        r.close()


def render(scene: dict[str, Any], out: Path, resolve, tmp, *, crf: int = 18) -> Path:
    from .video_ops import add_audio, export

    if out.suffix.lower() == ".gif":
        mid = tmp(".mp4")
        render({**scene, "audio": None}, mid, resolve, tmp, crf=14)
        return export(mid, out, fps=min(20.0, float(scene.get("fps", 30))))
    r = Renderer(scene, resolve)
    transparent = bool(scene.get("transparent"))
    ext = out.suffix.lower()
    if transparent and ext not in (".mov", ".webm"):
        raise MediaError("Transparent renders need a .mov (ProRes 4444) or .webm (VP9 alpha) output.")
    exe = find_tools().ffmpeg
    if not exe:
        raise MediaError("ffmpeg not found")
    target = out if not (scene.get("audio") or _layer_audio(scene, r.duration)) else tmp(
        ext if ext in (".mov", ".webm", ".mkv") else ".mp4")
    if transparent and ext == ".mov":
        codec = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    elif transparent:
        codec = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", "30", "-b:v", "0"]
    elif ext == ".webm":
        codec = ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0"]
    else:
        codec = ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{r.W}x{r.H}", "-r", str(r.fps), "-i", "-", *codec, str(target)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = int(round(r.duration * r.fps))
    try:
        for f in range(frames):
            img = r.frame(f / r.fps)
            assert proc.stdin is not None
            proc.stdin.write(img.tobytes())
        assert proc.stdin is not None
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        if proc.wait() != 0:
            raise MediaError("ffmpeg failed while encoding: " + err[-600:])
    except BrokenPipeError:
        err = proc.stderr.read().decode() if proc.stderr else ""
        raise MediaError("ffmpeg stopped while encoding: " + err[-600:]) from None
    finally:
        r.close()
        if proc.poll() is None:
            proc.kill()
    if scene.get("audio") and not _layer_audio(scene, r.duration):
        a = scene["audio"]
        apath = resolve(a if isinstance(a, str) else a["path"])
        vol = 1.0 if isinstance(a, str) else float(a.get("volume", 1.0))
        fade = 0.5 if isinstance(a, str) else float(a.get("fade_out", 0.5))
        add_audio(target, apath, out, mode="replace", audio_volume=vol, fade_out=fade)
    elif target != out:
        mix_scene_audio(scene, target, out, resolve, r.duration)
    return out


def _layer_audio(scene: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    """Video layers whose sound should be heard (audio: true), with when and how loud."""
    found = []
    for L in scene.get("layers", []):
        if isinstance(L, dict) and L.get("type") == "video" and L.get("audio"):
            start = float(L.get("start", 0))
            end = min(float(L.get("end", duration)), duration)
            if end > start:
                found.append({"path": L["path"], "start": start, "end": end,
                              "source_start": float(L.get("source_start", 0) or 0),
                              "volume": float(L.get("volume", 1.0)), "fade_in": float(L.get("audio_fade_in", 0)),
                              "fade_out": float(L.get("audio_fade_out", 0))})
    return found


def mix_scene_audio(scene: dict[str, Any], video: Path, out: Path, resolve, duration: float) -> Path:
    """Lay the scene's music and every audible video layer's sound under the picture, each at its own time."""
    from .core import run_ffmpeg

    tracks = []
    if scene.get("audio"):
        a = scene["audio"]
        tracks.append({"path": a if isinstance(a, str) else a["path"], "start": 0.0, "end": duration,
                       "source_start": 0.0 if isinstance(a, str) else float(a.get("trim_start", 0)),
                       "volume": 1.0 if isinstance(a, str) else float(a.get("volume", 1.0)), "fade_in": 0.0,
                       "fade_out": 0.5 if isinstance(a, str) else float(a.get("fade_out", 0.5))})
    tracks += _layer_audio(scene, duration)
    args = ["-i", str(video)]
    parts, labels = [], []
    for n, tr in enumerate(tracks, start=1):
        src = resolve(tr["path"])
        if not probe(src).get("has_audio"):
            continue
        if tr["source_start"]:
            args += ["-ss", f"{tr['source_start']:.3f}"]
        args += ["-i", str(src)]
        length = tr["end"] - tr["start"]
        chain = f"[{len(labels) + 1}:a]atrim=0:{length:.3f},asetpts=PTS-STARTPTS,volume={tr['volume']}"
        if tr["fade_in"]:
            chain += f",afade=t=in:st=0:d={tr['fade_in']}"
        if tr["fade_out"]:
            chain += f",afade=t=out:st={max(0.0, length - tr['fade_out']):.3f}:d={tr['fade_out']}"
        chain += f",adelay={int(round(tr['start'] * 1000))}:all=1[a{n}]"
        parts.append(chain)
        labels.append(f"[a{n}]")
    if not labels:
        import shutil

        shutil.copyfile(video, out)
        return out
    parts.append("".join(labels) + f"amix=inputs={len(labels)}:duration=longest:normalize=0,"
                 f"apad,atrim=0:{duration:.3f}[aout]")
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
                       "-c:a", "aac" if out.suffix.lower() != ".webm" else "libopus", "-b:a", "192k",
                       "-t", f"{duration:.3f}", str(out)])
    return out


# ------------------------------------------------------------------ templates

STYLES = {
    "dark": {"bg": {"gradient": ["#0f0f17", "#1c1c2b"], "direction": "vertical"}, "fg": "#ffffff", "sub": "#b8b8d0", "accent": "#ff3d71"},
    "light": {"bg": {"gradient": ["#fafafa", "#e9ecf2"], "direction": "vertical"}, "fg": "#111111", "sub": "#555566", "accent": "#2f6bff"},
    "neon": {"bg": "#05010f", "fg": "#f6f0ff", "sub": "#00f0ff", "accent": "#ff00c8"},
    "cinematic": {"bg": "#000000", "fg": "#f2e9dc", "sub": "#a89f91", "accent": "#d4a24c"},
    "sakura": {"bg": {"gradient": ["#1b0f14", "#3a1d2b"], "direction": "vertical"}, "fg": "#ffe8f0", "sub": "#f4a7c0", "accent": "#ff7aa8"},
}


def template(name: str, p: dict[str, Any]) -> dict[str, Any]:
    """Return a ready-to-render scene dict for a named template (the AI can edit it before rendering)."""
    if name in EXTRA_TEMPLATES:
        return EXTRA_TEMPLATES[name](p)
    W, H = int(p.get("width", 1920)), int(p.get("height", 1080))
    style = STYLES.get(p.get("style", "dark"), STYLES["dark"])
    accent = p.get("accent", style["accent"])
    dur = float(p.get("duration", 4))
    font = p.get("font")
    s = min(W, H) / 1080
    base = {"width": W, "height": H, "fps": int(p.get("fps", 30)), "duration": dur, "background": p.get("background", style["bg"])}
    if name == "title_card":
        layers = [
            {"type": "text", "text": p.get("title", "Title"), "x": "50%", "y": "46%", "size": int(130 * s), "bold": True,
             "font": font, "color": p.get("color", style["fg"]), "end": dur, "in": {"preset": "slide_up", "duration": 0.7},
             "out": {"preset": "fade", "duration": 0.5}},
            {"type": "rect", "x": "50%", "y": "58%", "width": int(W * 0.22), "height": max(4, int(8 * s)), "color": accent,
             "radius": 4, "start": 0.3, "end": dur, "animate": {"scale_x": [{"t": 0, "v": 0}, {"t": 0.6, "v": 1, "ease": "expo_out"}]},
             "out": {"preset": "fade", "duration": 0.5}},
        ]
        if p.get("subtitle"):
            layers.append({"type": "text", "text": p["subtitle"], "x": "50%", "y": "66%", "size": int(52 * s), "font": font,
                           "color": style["sub"], "start": 0.5, "end": dur, "in": {"preset": "fade", "duration": 0.6},
                           "out": {"preset": "fade", "duration": 0.5}})
        return {**base, "layers": layers}
    if name == "lower_third":
        x0 = int(W * 0.06)
        y0 = int(H * 0.78)
        bar_w = int(W * 0.34)
        return {**base, "transparent": bool(p.get("transparent", False)),
                "background": p.get("background", "#00000000" if p.get("transparent") else style["bg"]),
                "layers": [
                    {"type": "rect", "anchor_point": "left", "x": x0, "y": y0, "width": bar_w, "height": int(120 * s),
                     "color": [0, 0, 0, 170], "radius": 10, "end": dur, "in": {"preset": "wipe", "duration": 0.5},
                     "out": {"preset": "fade", "duration": 0.4}},
                    {"type": "rect", "anchor_point": "left", "x": x0, "y": y0, "width": int(10 * s), "height": int(120 * s),
                     "color": accent, "end": dur, "in": {"preset": "fade", "duration": 0.2}, "out": {"preset": "fade", "duration": 0.4}},
                    {"type": "text", "anchor_point": "left", "text": p.get("name", "Name Surname"), "x": x0 + int(36 * s),
                     "y": y0 - int(22 * s), "size": int(50 * s), "bold": True, "font": font, "color": "white", "start": 0.25,
                     "end": dur, "in": {"preset": "slide_right", "duration": 0.5}, "out": {"preset": "fade", "duration": 0.4}},
                    {"type": "text", "anchor_point": "left", "text": p.get("role", "Title / Role"), "x": x0 + int(36 * s),
                     "y": y0 + int(30 * s), "size": int(34 * s), "font": font, "color": accent, "start": 0.4, "end": dur,
                     "in": {"preset": "slide_right", "duration": 0.5}, "out": {"preset": "fade", "duration": 0.4}},
                ]}
    if name == "kinetic_text":
        words = p.get("words") or str(p.get("text", "Make it move")).split()
        per = dur / max(1, len(words))
        layers = []
        for k, w in enumerate(words):
            layers.append({"type": "text", "text": w, "x": "50%", "y": "50%", "size": int(p.get("size", 180) * s), "bold": True,
                           "font": font, "color": accent if k % 3 == 2 else style["fg"], "start": k * per,
                           "end": (k + 1) * per, "in": {"preset": ["pop", "slide_up", "zoom_out", "drop"][k % 4], "duration": min(0.35, per * 0.6)}})
        return {**base, "layers": layers}
    if name == "typewriter":
        return {**base, "layers": [
            {"type": "text", "text": p.get("text", "Once upon a time..."), "x": "50%", "y": "50%", "size": int(p.get("size", 72) * s),
             "font": p.get("font", "DejaVu Sans Mono"), "color": style["fg"], "max_width": int(W * 0.8), "align": "left",
             "end": dur, "animate": {"reveal": [{"t": 0, "v": 0}, {"t": dur * 0.75, "v": 1, "ease": "linear"}]}}]}
    if name == "countdown":
        n = int(p.get("from", 3))
        per = dur / max(1, n)
        layers = []
        for k in range(n):
            layers.append({"type": "ellipse", "x": "50%", "y": "50%", "width": int(420 * s), "height": int(420 * s), "color": None,
                           "stroke_color": accent, "stroke_width": int(12 * s), "start": k * per, "end": (k + 1) * per,
                           "animate": {"scale": [{"t": 0, "v": 1.3}, {"t": per, "v": 0.9, "ease": "ease_out"}],
                                       "opacity": [{"t": 0, "v": 1}, {"t": per, "v": 0.2}]}})
            layers.append({"type": "text", "text": str(n - k), "x": "50%", "y": "50%", "size": int(260 * s), "bold": True,
                           "font": font, "color": style["fg"], "start": k * per, "end": (k + 1) * per,
                           "in": {"preset": "pop", "duration": 0.3}})
        return {**base, "layers": layers}
    if name == "logo_reveal":
        if not p.get("logo"):
            raise MediaError("logo_reveal needs logo: path to an image (PNG with transparency works best)")
        layers = [
            {"type": "ellipse", "x": "50%", "y": "45%", "width": int(700 * s), "height": int(700 * s), "color": None,
             "stroke_color": accent, "stroke_width": int(6 * s), "end": dur,
             "animate": {"scale": [{"t": 0, "v": 0.2}, {"t": 1.0, "v": 1.2, "ease": "expo_out"}],
                         "opacity": [{"t": 0, "v": 1}, {"t": 1.2, "v": 0}]}},
            {"type": "image", "path": p["logo"], "x": "50%", "y": "45%", "width": int(p.get("logo_width", 420) * s), "end": dur,
             "in": {"preset": "pop", "duration": 0.8}, "out": {"preset": "fade", "duration": 0.5}},
        ]
        if p.get("tagline"):
            layers.append({"type": "text", "text": p["tagline"], "x": "50%", "y": "78%", "size": int(54 * s), "font": font,
                           "color": style["sub"], "start": 0.9, "end": dur, "in": {"preset": "blur_in", "duration": 0.7},
                           "out": {"preset": "fade", "duration": 0.5}})
        return {**base, "layers": layers}
    if name == "quote":
        return {**base, "layers": [
            {"type": "text", "text": "“", "x": "50%", "y": "24%", "size": int(260 * s), "font": font, "color": accent,
             "end": dur, "in": {"preset": "fade", "duration": 0.6}},
            {"type": "text", "text": p.get("text", "Simplicity is the ultimate sophistication."), "x": "50%", "y": "50%",
             "size": int(76 * s), "font": font, "max_width": int(W * 0.75), "color": style["fg"], "start": 0.3, "end": dur,
             "in": {"preset": "blur_in", "duration": 0.9}, "out": {"preset": "fade", "duration": 0.5}},
            {"type": "text", "text": "— " + p.get("author", "Leonardo da Vinci"), "x": "50%", "y": "76%", "size": int(44 * s),
             "font": font, "color": style["sub"], "start": 1.2, "end": dur, "in": {"preset": "slide_up", "duration": 0.6},
             "out": {"preset": "fade", "duration": 0.5}},
        ]}
    if name == "end_card":
        return {**base, "layers": [
            {"type": "text", "text": p.get("title", "Thanks for watching"), "x": "50%", "y": "40%", "size": int(110 * s), "bold": True,
             "font": font, "color": style["fg"], "end": dur, "in": {"preset": "zoom", "duration": 0.7}},
            {"type": "rect", "x": "50%", "y": "60%", "width": int(520 * s), "height": int(110 * s), "radius": int(55 * s),
             "color": accent, "start": 0.5, "end": dur, "in": {"preset": "pop", "duration": 0.5}},
            {"type": "text", "text": p.get("button", "Subscribe"), "x": "50%", "y": "60%", "size": int(54 * s), "bold": True,
             "font": font, "color": "white", "start": 0.6, "end": dur, "in": {"preset": "pop", "duration": 0.5}},
        ]}
    raise MediaError(f"Unknown template {name!r}. Options: {', '.join(TEMPLATES)}")


TEMPLATES = ["title_card", "lower_third", "kinetic_text", "typewriter", "countdown", "logo_reveal", "quote", "end_card"]

from . import motion_extra  # noqa: E402,F401  (registers extra layer types and templates)
