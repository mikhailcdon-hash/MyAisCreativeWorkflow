"""Node-based compositing, like DaVinci Resolve's Fusion page or Nuke.

A comp is a set of named nodes wired together; each node takes pictures from the nodes it names and makes a
new one. The output node's picture is rendered for every frame (or once, for a still). Because each node
names its inputs, one source can feed several branches: key a green screen once, then use the key both to cut
out the actor and as a matte for a glow, merge the results in any order.

    {"width": 1920, "height": 1080, "fps": 30, "duration": 5,
     "nodes": {
        "plate":  {"type": "media", "path": "inputs/street.mp4"},
        "actor":  {"type": "media", "path": "inputs/greenscreen.mp4"},
        "keyed":  {"type": "effect", "input": "actor", "operations": [{"op": "chroma_key", "color": "#00ff00"}]},
        "moved":  {"type": "transform", "input": "keyed", "x": -200, "scale": 0.8},
        "graded": {"type": "effect", "input": "plate", "operations": [{"op": "adjust", "brightness": -0.1}]},
        "comp":   {"type": "merge", "background": "graded", "foreground": "moved"}},
     "output": "comp"}
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from . import frame_engine as FE
from . import image_ops as I
from .core import MediaError, find_tools, parse_color, probe

TYPES = ("media", "color", "effect", "transform", "merge", "matte", "mask", "blur_matte")
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".avif"}


def _rel(v: Any, full: float) -> float:
    if isinstance(v, str) and v.strip().endswith("%"):
        return float(v.strip()[:-1]) / 100 * full
    return float(v)


class Comp:
    def __init__(self, comp: dict[str, Any], resolve: Callable[[str], Path]):
        if not isinstance(comp, dict) or not isinstance(comp.get("nodes"), dict) or not comp["nodes"]:
            raise MediaError("A comp needs nodes: {name: {type, ...}} and output: the name of the last node.")
        self.resolve = resolve
        self.W, self.H = int(comp.get("width", 1920)), int(comp.get("height", 1080))
        if not (16 <= self.W <= 8192 and 16 <= self.H <= 8192):
            raise MediaError("width and height are 16 to 8192 pixels.")
        self.W -= self.W % 2
        self.H -= self.H % 2
        self.fps = float(comp.get("fps", 30))
        if not 1 <= self.fps <= 120:
            raise MediaError("fps is 1 to 120.")
        self.nodes: dict[str, dict[str, Any]] = comp["nodes"]
        if len(self.nodes) > 200:
            raise MediaError("A comp can have up to 200 nodes.")
        self.out = comp.get("output") or list(self.nodes)[-1]
        if self.out not in self.nodes:
            raise MediaError(f"output {self.out!r} is not one of the nodes: {', '.join(self.nodes)}.")
        self.videos: dict[str, float] = {}
        self.stills: dict[str, Image.Image] = {}
        self.readers: dict[str, Any] = {}
        self._check()
        dur = comp.get("duration")
        if dur is None and self.videos:
            dur = max(self.videos.values())
        self.duration = float(dur) if dur is not None else None
        if self.duration is not None and not 0 < self.duration <= 3600:
            raise MediaError("duration is up to 3600 seconds.")

    # -------------------------------------------------------------- checks

    def _inputs(self, name: str, node: dict[str, Any]) -> list[str]:
        keys = {"effect": ["input"], "transform": ["input"], "merge": ["background", "foreground", "mask"],
                "matte": ["input", "matte"], "mask": ["input"], "blur_matte": ["input"]}.get(node.get("type"), [])
        return [node[k] for k in keys if node.get(k) is not None]

    def _check(self) -> None:
        for name, node in self.nodes.items():
            if not isinstance(node, dict):
                raise MediaError(f"Node {name!r} must be an object with a type.")
            typ = node.get("type")
            if typ not in TYPES:
                raise MediaError(f"Node {name!r} has unknown type {typ!r}. Types: {', '.join(TYPES)}.")
            for ref in self._inputs(name, node):
                if ref not in self.nodes:
                    raise MediaError(f"Node {name!r} takes {ref!r}, which isn't a node.")
            need = {"effect": "input", "transform": "input", "merge": "foreground", "matte": "matte",
                    "mask": "input", "media": "path", "blur_matte": "input"}.get(typ)
            if need and node.get(need) is None:
                raise MediaError(f"Node {name!r} ({typ}) needs {need}.")
            if typ == "merge" and node.get("background") is None:
                raise MediaError(f"Node {name!r} (merge) needs background and foreground.")
            if typ in ("effect", "transform", "merge", "mask", "matte", "blur_matte", "color"):
                FE.check_keyframes({k: v for k, v in node.items() if k != "type"}, f"nodes.{name}")
            if typ == "media":
                path = self.resolve(str(node["path"]))
                if path.suffix.lower() in _IMAGE_EXT:
                    with I.load_image(path) as im:
                        self.stills[name] = self._fit(I.to_rgba(im), node.get("fit", "contain"))
                else:
                    info = probe(path)
                    if not info.get("has_video"):
                        raise MediaError(f"Node {name!r}: {path.name} has no picture.")
                    d = float(info.get("duration") or 0) - float(node.get("source_start", 0))
                    self.videos[name] = max(0.04, d)
        # no loops
        state: dict[str, int] = {}

        def visit(n: str, chain: list[str]) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise MediaError("The nodes loop back on themselves: " + " -> ".join(chain + [n]) + ".")
            state[n] = 1
            for ref in self._inputs(n, self.nodes[n]):
                visit(ref, chain + [n])
            state[n] = 2

        visit(self.out, [])

    def _fit(self, im: Image.Image, fit: str) -> Image.Image:
        W, H = self.W, self.H
        if fit == "stretch":
            return im.resize((W, H), Image.LANCZOS)
        if fit == "none":
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2), im)
            return canvas
        k = (max if fit == "fill" else min)(W / im.width, H / im.height)
        if fit not in ("fill", "contain"):
            raise MediaError(f"fit is fill, contain, stretch or none, not {fit!r}.")
        r = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        canvas.paste(r, ((W - r.width) // 2, (H - r.height) // 2), r)
        return canvas

    # -------------------------------------------------------------- evaluation

    def _media(self, name: str, node: dict[str, Any], t: float, sequential: bool) -> Image.Image:
        if name in self.stills:
            return self.stills[name]
        from .motion import VideoReader

        fit = node.get("fit", "contain")
        fit = "contain" if fit == "none" else fit
        if not sequential:  # a single frame (preview or still): read just that one
            r = VideoReader(self.resolve(str(node["path"])), self.W, self.H, self.fps, loop=False, fit=fit,
                            source_start=float(node.get("source_start", 0)) + t)
            try:
                return r.next().copy()
            finally:
                r.close()
        if name not in self.readers:
            self.readers[name] = VideoReader(self.resolve(str(node["path"])), self.W, self.H, self.fps,
                                             loop=bool(node.get("loop", False)), fit=fit,
                                             source_start=float(node.get("source_start", 0)))
        return self.readers[name].next()

    def frame(self, t: float, sequential: bool = False) -> Image.Image:
        memo: dict[str, Image.Image] = {}

        def ev(name: str) -> Image.Image:
            if name in memo:
                return memo[name]
            raw = self.nodes[name]
            typ = raw["type"]
            node = FE.at_time({k: v for k, v in raw.items() if k != "type"}, t) if typ != "media" else raw
            if typ == "media":
                im = self._media(name, raw, t, sequential)
            elif typ == "color":
                im = Image.new("RGBA", (self.W, self.H), parse_color(node.get("color", "black")))
            elif typ == "effect":
                im = ev(node["input"])
                for op in node.get("operations") or []:
                    im = I.apply_op(im, op, self.resolve)
                im = I.to_rgba(im)
                if im.size != (self.W, self.H):
                    im = self._fit(im, "contain")
            elif typ == "transform":
                im = self._transform(ev(node["input"]), node)
            elif typ == "merge":
                im = self._merge(ev(node["background"]), ev(node["foreground"]), node,
                                 ev(node["mask"]) if node.get("mask") else None)
            elif typ == "matte":
                src = ev(node["input"]) if node.get("input") else Image.new("RGBA", (self.W, self.H), "white")
                im = self._matte(src, ev(node["matte"]), node)
            elif typ == "mask":
                from . import image_extra as IX

                src = ev(node["input"])
                spec = node.get("mask")
                if spec:
                    from pydantic import ValidationError

                    try:
                        ms = [IX.Mask(**m) for m in (spec if isinstance(spec, list) else [spec])]
                    except (TypeError, ValidationError) as e:
                        raise MediaError(f"Node {name!r}: bad mask ({str(e).splitlines()[0]}).") from None
                    m = IX.combine_masks(src, ms, self.resolve)
                else:
                    m = np.ones((self.H, self.W), np.float32)
                if node.get("invert"):
                    m = 1 - m
                arr = np.asarray(src, np.float32).copy()
                arr[..., 3] *= m
                im = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")
            else:  # blur_matte: soften the edge of the alpha
                from PIL import ImageFilter

                src = ev(node["input"])
                rad = float(node.get("radius", 4))
                a = src.getchannel("A").filter(ImageFilter.GaussianBlur(max(0.0, rad)))
                im = src.copy()
                im.putalpha(a)
            memo[name] = im
            return im

        return ev(self.out)

    def _transform(self, im: Image.Image, n: dict[str, Any]) -> Image.Image:
        scale = float(n.get("scale", 1.0))
        sx, sy = scale * float(n.get("scale_x", 1.0)), scale * float(n.get("scale_y", 1.0))
        rot = float(n.get("rotation", 0.0))
        dx, dy = _rel(n.get("x", 0), self.W), _rel(n.get("y", 0), self.H)
        op = float(n.get("opacity", 1.0))
        if not (0 < sx <= 20 and 0 < sy <= 20):
            raise MediaError("scale is above 0 and at most 20.")
        out = im
        if (sx, sy) != (1.0, 1.0):
            out = im.resize((max(1, round(im.width * sx)), max(1, round(im.height * sy))), Image.BICUBIC)
        if rot:
            out = out.rotate(-rot, resample=Image.BICUBIC, expand=True)
        canvas = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        x = round((self.W - out.width) / 2 + dx)
        y = round((self.H - out.height) / 2 + dy)
        canvas = I.composite_layer(canvas, out, x, y, "normal", 1.0)
        if op < 1:
            a = np.asarray(canvas.getchannel("A"), np.float32) * max(0.0, op)
            canvas.putalpha(Image.fromarray(a.astype(np.uint8), "L"))
        return canvas

    def _merge(self, bg: Image.Image, fg: Image.Image, n: dict[str, Any], mask: Optional[Image.Image]) -> Image.Image:
        mode = str(n.get("blend", "normal"))
        op = float(n.get("opacity", 1.0))
        if mask is not None:
            fg = self._matte(fg, mask, {"channel": n.get("mask_channel", "alpha"), "invert": n.get("mask_invert"),
                                        "multiply": True})
        try:
            return I.composite_layer(bg, fg, 0, 0, mode, op)
        except MediaError:
            raise MediaError(f"Unknown blend {mode!r}. Options: normal, multiply, screen, overlay, add, subtract, "
                             "darken, lighten, difference, soft_light, hard_light.") from None

    def _matte(self, src: Image.Image, matte: Image.Image, n: dict[str, Any]) -> Image.Image:
        ch = str(n.get("channel", "alpha"))
        m = np.asarray(matte, np.float32) / 255
        if ch == "alpha":
            a = m[..., 3]
        elif ch == "luma":
            a = (0.2126 * m[..., 0] + 0.7152 * m[..., 1] + 0.0722 * m[..., 2]) * m[..., 3]
        else:
            raise MediaError("A matte's channel is alpha or luma.")
        if n.get("invert"):
            a = 1 - a
        arr = np.asarray(src, np.float32).copy()
        arr[..., 3] = arr[..., 3] * a if n.get("multiply", True) else a * 255
        return Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")

    def close(self) -> None:
        for r in self.readers.values():
            r.close()


def render(comp: dict[str, Any], out: Path, resolve, *, crf: int = 18) -> dict[str, Any]:
    import subprocess

    c = Comp(comp, resolve)
    if c.duration is None or out.suffix.lower() in _IMAGE_EXT:
        im = c.frame(float(comp.get("at", 0)))
        if out.suffix.lower() in (".jpg", ".jpeg"):
            im = im.convert("RGB")
        im.save(out)
        c.close()
        return {"kind": "still", "width": c.W, "height": c.H, "nodes": len(c.nodes)}
    exe = find_tools().ffmpeg
    if not exe:
        raise MediaError("ffmpeg not found")
    ext = out.suffix.lower()
    if ext == ".mov":
        codec = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    elif ext == ".webm":
        codec = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", "30", "-b:v", "0"]
    else:
        codec = ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart"]
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{c.W}x{c.H}", "-r", f"{c.fps:g}", "-i", "-", *codec, str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = max(1, int(math.ceil(c.duration * c.fps - 1e-6)))
    try:
        for f in range(frames):
            im = c.frame(f / c.fps, sequential=True)
            if ext not in (".mov", ".webm"):  # flatten onto black for formats without transparency
                bgd = Image.new("RGBA", im.size, (0, 0, 0, 255))
                im = Image.alpha_composite(bgd, im)
            assert proc.stdin is not None
            proc.stdin.write(im.tobytes())
        assert proc.stdin is not None
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        if proc.wait() != 0:
            raise MediaError("ffmpeg failed while encoding: " + err[-600:])
    except BrokenPipeError:
        err = proc.stderr.read().decode() if proc.stderr else ""
        raise MediaError("ffmpeg stopped while encoding: " + err[-600:]) from None
    finally:
        c.close()
        if proc.poll() is None:
            proc.kill()
    return {"kind": "video", "frames": frames, "fps": c.fps, "duration": round(frames / c.fps, 3),
            "width": c.W, "height": c.H, "nodes": len(c.nodes)}


def preview(comp: dict[str, Any], out: Path, resolve, t: float, node: Optional[str] = None) -> Path:
    c = Comp({**comp, "output": node or comp.get("output")}, resolve)
    try:
        im = c.frame(t)
    finally:
        c.close()
    bgd = Image.new("RGBA", im.size, (40, 40, 40, 255))
    Image.alpha_composite(bgd, im).convert("RGB").save(out, quality=90)
    return out


__all__ = ["Comp", "render", "preview", "TYPES"]
