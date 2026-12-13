"""Frame-by-frame grading and effects for video: the colour page of a pro editor, driven by JSON.

A grade is a stack of nodes (like DaVinci Resolve's serial nodes). Each node runs any photo operations
(adjust, curves, hsl, split_tone, blur, sharpen, denoise, heal, redact, text, overlay, ...) on the frame and
blends the result back:
- window: where the node applies (rect, ellipse, linear, radial or image masks, feathered, invertible),
  like a Power Window or a Photoshop layer mask;
- qualifier: a colour or brightness key (e.g. only the skin tones, only the sky) worked out on every frame;
- track: the window follows whatever was under it on the first frame;
- mix: how strongly the node applies.
Any number anywhere in a node can be keyframed: {"keyframes": [{"t": 0, "v": 0}, {"t": 2, "v": 0.5,
"ease": "ease_in_out"}]} with t in seconds from the start of the output.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import image_ops as I
from . import image_extra as IX
from . import tracking as TR
from .core import MediaError, _need, explain_params, find_tools, probe
from .motion import EASINGS

SIZE_CHANGING = {"crop", "resize", "rotate", "pad", "trim", "perspective", "smart_crop", "fit_blur", "round_corners",
                 "border", "drop_shadow"}


class Node(BaseModel):
    """One correction in the stack."""
    model_config = ConfigDict(extra="forbid")
    name: Optional[str] = None
    operations: list[dict[str, Any]] = Field(default_factory=list)
    window: Optional[Union[dict[str, Any], list[dict[str, Any]]]] = None
    qualifier: Optional[Union[dict[str, Any], list[dict[str, Any]]]] = None
    track: bool = False
    track_box: Optional[list[float]] = Field(None, description="x, y, width, height to follow (default: the window's box)")
    mix: Any = 1.0
    enabled: bool = True


# ------------------------------------------------------------------ keyframes

def _is_kf(v: Any) -> bool:
    if isinstance(v, dict) and set(v) == {"keyframes"} and isinstance(v["keyframes"], list):
        return True
    return (isinstance(v, list) and len(v) > 0
            and all(isinstance(k, dict) and "t" in k and "v" in k for k in v))


def has_keyframes(obj: Any) -> bool:
    if _is_kf(obj) or (isinstance(obj, dict) and "expression" in obj):
        return True
    if isinstance(obj, dict):
        return any(has_keyframes(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_keyframes(v) for v in obj)
    return False


def _kf_value(spec: Any, t: float) -> Any:
    keys = spec["keyframes"] if isinstance(spec, dict) else spec
    keys = sorted(keys, key=lambda k: float(k["t"]))
    if t <= float(keys[0]["t"]):
        return keys[0]["v"]
    if t >= float(keys[-1]["t"]):
        return keys[-1]["v"]
    for a, b in zip(keys, keys[1:]):
        ta, tb = float(a["t"]), float(b["t"])
        if ta <= t <= tb:
            va, vb = a["v"], b["v"]
            if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)) or tb == ta:
                return va  # text, colours and the like hold until the next key
            ease = EASINGS.get(str(b.get("ease", "linear")), EASINGS["linear"])
            u = ease((t - ta) / (tb - ta))
            return va + (vb - va) * u
    return keys[-1]["v"]


def _expr_value(spec: dict, t: float, extra: Optional[dict] = None) -> Any:
    from . import expressions as EX

    keys = spec.get("keyframes")
    fn = (lambda tt: _kf_value(keys, tt)) if keys else None
    value = fn(t) if fn else spec.get("value")
    times = [float(k["t"]) for k in keys] if keys else []
    return EX.evaluate(spec["expression"], t, value, keys=fn, key_times=times,
                       extra={**(extra or {}), "seed": spec.get("seed", 0)})


def at_time(obj: Any, t: float, extra: Optional[dict] = None) -> Any:
    """Replace every keyframed value or expression in obj by its value at time t."""
    from . import expressions as EX

    if EX.is_expr(obj):
        return _expr_value(obj, t, extra)
    if _is_kf(obj):
        return _kf_value(obj, t)
    if isinstance(obj, dict):
        return {k: at_time(v, t, extra) for k, v in obj.items()}
    if isinstance(obj, list):
        return [at_time(v, t, extra) for v in obj]
    return obj


def check_keyframes(obj: Any, where: str = "grade") -> None:
    from . import expressions as EX

    if isinstance(obj, dict) and "expression" in obj:
        if not EX.is_expr(obj):
            raise MediaError(f"{where}: an expression takes only expression, keyframes, value and seed.")
        EX.compile_expr(obj["expression"])
        if obj.get("keyframes"):
            check_keyframes(obj["keyframes"], where)
        return
    if _is_kf(obj):
        keys = obj["keyframes"] if isinstance(obj, dict) else obj
        for k in keys:
            try:
                float(k["t"])
            except (TypeError, ValueError):
                raise MediaError(f"Keyframe times in {where} must be seconds, got {k.get('t')!r}") from None
            if "ease" in k and k["ease"] not in EASINGS:
                raise MediaError(f"Unknown ease {k['ease']!r}. Options: {', '.join(EASINGS)}")
        return
    if isinstance(obj, dict):
        for key, v in obj.items():
            check_keyframes(v, f"{where}.{key}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_keyframes(v, f"{where}[{i}]")


# ------------------------------------------------------------------ masks

def _masks(spec: Any) -> list[IX.Mask]:
    items = spec if isinstance(spec, list) else [spec]
    out = []
    for m in items:
        try:
            out.append(IX.Mask(**m))
        except ValidationError as e:
            raise MediaError(explain_params("", f"mask {m.get('kind', '?')}", e, list(IX.Mask.model_fields))) from None
        except TypeError:
            raise MediaError(f"A mask must be an object like {{'kind': 'ellipse', ...}}, got {m!r}") from None
    return out


def _shift(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0:
        return arr
    out = np.zeros_like(arr)
    H, W = arr.shape
    xs0, xd0 = (0, dx) if dx >= 0 else (-dx, 0)
    ys0, yd0 = (0, dy) if dy >= 0 else (-dy, 0)
    w, h = W - abs(dx), H - abs(dy)
    if w > 0 and h > 0:
        out[yd0:yd0 + h, xd0:xd0 + w] = arr[ys0:ys0 + h, xs0:xs0 + w]
    return out


def _mask_box(arr: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    ys, xs = np.nonzero(arr > 0.5)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)


# ------------------------------------------------------------------ engine

class Grade:
    def __init__(self, nodes: list[dict[str, Any]], size: tuple[int, int], resolve: Callable[[str], Path]):
        if not nodes:
            raise MediaError("Give at least one node, e.g. [{'operations': [{'op': 'adjust', 'contrast': 0.2}]}]")
        if len(nodes) > 30:
            raise MediaError("At most 30 nodes in one grade.")
        self.size = size
        self.resolve = resolve
        self.nodes: list[Node] = []
        for i, raw in enumerate(nodes):
            if not isinstance(raw, dict):
                raise MediaError(f"Node {i + 1} must be an object with operations, window, qualifier, mix.")
            try:
                n = Node(**raw)
            except ValidationError as e:
                raise MediaError(explain_params("", f"node {i + 1}", e, list(Node.model_fields))) from None
            check_keyframes(raw, f"node {i + 1}")
            for op in n.operations:
                name = op.get("op") if isinstance(op, dict) else None
                if not name:
                    raise MediaError(f"Node {i + 1}: each operation needs an 'op', got {op!r}")
                if name in SIZE_CHANGING:
                    raise MediaError(f"Node {i + 1}: '{name}' changes the frame size, so it can't be part of a grade. "
                                     f"Use video_edit for crops and resizes.")
            if n.track and not n.window and not n.track_box:
                raise MediaError(f"Node {i + 1}: track needs a window (or track_box) to follow.")
            self.nodes.append(n)
        self._static_window: dict[int, Optional[np.ndarray]] = {}
        self.offsets: dict[int, list[tuple[float, float]]] = {}
        # validate every node once at t=0 so mistakes show up before rendering starts
        blank = Image.new("RGB", size, (128, 128, 128))
        self.apply(blank, 0.0, -1)

    def window_at(self, i: int, n: Node, im: Image.Image, t: float) -> Optional[np.ndarray]:
        if not n.window:
            return None
        if i in self._static_window:
            arr = self._static_window[i]
        else:
            spec = at_time(n.window, t)
            arr = IX.combine_masks(im, _masks(spec), self.resolve)
            if not has_keyframes(n.window):
                self._static_window[i] = arr
        return arr

    def prepare_tracks(self, src: Path, start: float, end: Optional[float], fps: float) -> None:
        for i, n in enumerate(self.nodes):
            if not (n.enabled and n.track):
                continue
            if n.track_box:
                if len(n.track_box) != 4:
                    raise MediaError("track_box is [x, y, width, height] in pixels.")
                box = tuple(float(v) for v in n.track_box)
            else:
                first = IX.combine_masks(Image.new("RGB", self.size), _masks(at_time(n.window, 0.0)), self.resolve)
                box = _mask_box(first)
                if box is None:
                    raise MediaError(f"Node {i + 1}: the window is empty, so there is nothing to track.")
                # follow the middle of the window: big windows track better on a smaller central patch
                bx, by, bw, bh = box
                cw, chh = max(16.0, bw * 0.5), max(16.0, bh * 0.5)
                box = (bx + (bw - cw) / 2, by + (bh - chh) / 2, cw, chh)
            tr = TR.track_box(src, box, start=start, end=end, fps=fps)
            c0 = tr["centres"][0]
            self.offsets[i] = [(x - c0[0], y - c0[1]) for x, y in tr["centres"]]

    def apply(self, im: Image.Image, t: float, frame_index: int) -> Image.Image:
        cur = im.convert("RGB")
        for i, n in enumerate(self.nodes):
            if not n.enabled:
                continue
            spec_ops = at_time(n.operations, t)
            mix = float(at_time(n.mix, t))
            if mix <= 0:
                continue
            edited = cur
            for op in spec_ops:
                edited = I.apply_op(edited, op, self.resolve)
            mask = self.window_at(i, n, cur, t)
            if mask is not None and i in self.offsets and frame_index >= 0:
                offs = self.offsets[i]
                dx, dy = offs[min(frame_index, len(offs) - 1)]
                mask = _shift(mask, dx, dy)
            if n.qualifier:
                q = IX.combine_masks(cur, _masks(at_time(n.qualifier, t)), self.resolve)
                mask = q if mask is None else mask * q
            if mask is None and mix >= 1:
                cur = edited.convert("RGB")
            else:
                full = np.ones((cur.height, cur.width), np.float32) if mask is None else mask
                cur = IX.blend_with_mask(cur, edited, full, min(1.0, mix)).convert("RGB")
        return cur


def render(src: Path, out: Path, nodes: list[dict[str, Any]], resolve: Callable[[str], Path], *,
           start: float = 0.0, end: Optional[float] = None, crf: int = 18, preset: str = "medium",
           workers: Optional[int] = None) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_video"):
        raise MediaError(f"{src.name} has no picture to grade.")
    W, H = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 30) or 30.0
    dur = float(info.get("duration") or 0)
    if end is not None and end <= start:
        raise MediaError("end must be after start.")
    if start >= dur > 0:
        raise MediaError(f"start {start}s is past the end of the {dur:.1f}s clip.")
    grade = Grade(nodes, (W, H), resolve)
    grade.prepare_tracks(src, start, end, fps)
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-"]
    if info.get("has_audio"):
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(src)]
        if end is not None:
            cmd += ["-t", f"{end - start:.3f}"]
        cmd += ["-map", "0:v", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)]
    errf = tempfile.TemporaryFile()
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errf)
    n_workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    count = 0
    try:
        with ThreadPoolExecutor(n_workers) as pool:
            pending: deque = deque()
            frames = TR.read_frames(src, W, H, start=start, end=end, fps=fps)
            for idx, arr in enumerate(frames):
                pending.append(pool.submit(grade.apply, Image.fromarray(arr, "RGB"), idx / fps, idx))
                if len(pending) >= n_workers * 2:
                    enc.stdin.write(np.asarray(pending.popleft().result(), np.uint8).tobytes())  # type: ignore[union-attr]
                    count += 1
            while pending:
                enc.stdin.write(np.asarray(pending.popleft().result(), np.uint8).tobytes())  # type: ignore[union-attr]
                count += 1
    except BrokenPipeError:
        pass
    finally:
        if enc.stdin:
            try:
                enc.stdin.close()
            except BrokenPipeError:
                pass
        rc = enc.wait()
    if rc != 0 or count == 0:
        errf.seek(0)
        tail = errf.read().decode("utf-8", "replace").strip().splitlines()[-8:]
        raise MediaError("Rendering the grade failed" + (":\n" + "\n".join(tail) if tail else " (no frames read)."))
    return {"frames": count, "fps": fps, "nodes": len(grade.nodes),
            "tracked_nodes": [i + 1 for i in grade.offsets]}


def preview(src: Path, out: Path, nodes: list[dict[str, Any]], resolve: Callable[[str], Path], t: float,
            *, start: float = 0.0) -> Path:
    """Grade the single frame at time t (seconds from start) and save it as an image, to check before rendering."""
    info = probe(src)
    W, H = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 30) or 30.0
    grade = Grade(nodes, (W, H), resolve)
    if any(n.track for n in grade.nodes):
        grade.prepare_tracks(src, start, start + t + 1.0 / fps, fps)
    idx = int(round(t * fps))
    arr = next(TR.read_frames(src, W, H, start=start + idx / fps, end=start + idx / fps + 2.0 / fps, fps=fps), None)
    if arr is None:
        raise MediaError(f"No frame at {t}s.")
    im = grade.apply(Image.fromarray(arr, "RGB"), t, idx)
    I.save_image(im, out)
    return out
