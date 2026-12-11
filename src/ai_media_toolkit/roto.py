"""Video cutouts (rotoscoping): separate a subject from its background in every frame, then put it on
transparency, a colour, a blurred copy of the original background, or another picture or video. The matte
can be saved on its own for use as a track matte in motion_render.

The matte comes from any selection (automatic subject or sky, colour or brightness keys, shapes...). Give
`box` around the subject on the first frame and it is tracked through the shot, so the automatic subject
selection only looks there; that keeps it locked on the right thing in busy shots. Mattes are smoothed over
time so edges don't flicker.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageFilter
from pydantic import TypeAdapter, ValidationError

from . import image_extra as IX
from . import image_ops as I
from . import tracking as TR
from .core import MediaError, _need, find_tools, kind_of, probe


def _mask_specs(mask: Any) -> list[IX.Mask]:
    if mask is None:
        mask = {"kind": "subject"}
    try:
        m = TypeAdapter(IX.Union[IX.Mask, list[IX.Mask]]).validate_python(mask)
    except ValidationError as e:
        raise MediaError("Bad mask: " + "; ".join(f"{'.'.join(str(p) for p in er['loc'])}: {er['msg']}"
                                                 for er in e.errors(include_url=False))) from None
    return m if isinstance(m, list) else [m]


def _box_window(W: int, H: int, cx: float, cy: float, bw: float, bh: float, grow: float) -> tuple[int, int, int, int]:
    w, h = bw * (1 + grow), bh * (1 + grow)
    x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    x1, y1 = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
    return x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)


class Matter:
    def __init__(self, specs: list[IX.Mask], size: tuple[int, int], resolve: Callable[[str], Path],
                 centres: Optional[list[tuple[float, float]]], box_size: Optional[tuple[float, float]]):
        self.specs, self.size, self.resolve = specs, size, resolve
        self.centres, self.box_size = centres, box_size

    def matte(self, frame: np.ndarray, idx: int) -> np.ndarray:
        W, H = self.size
        im = Image.fromarray(frame, "RGB")
        if self.centres is None or self.box_size is None:
            return IX.combine_masks(im, self.specs, self.resolve)
        cx, cy = self.centres[min(idx, len(self.centres) - 1)]
        x0, y0, x1, y1 = _box_window(W, H, cx, cy, *self.box_size, grow=0.5)
        sub = IX.combine_masks(im.crop((x0, y0, x1, y1)), self.specs, self.resolve)
        out = np.zeros((H, W), np.float32)
        out[y0:y1, x0:x1] = sub
        # fade out towards the edge of the search area so nothing outside it leaks in
        ix0, iy0, ix1, iy1 = _box_window(W, H, cx, cy, *self.box_size, grow=0.2)
        keep = np.zeros((H, W), np.uint8)
        keep[iy0:iy1, ix0:ix1] = 255
        feather = max(2.0, min(self.box_size) * 0.1)
        soft = np.asarray(Image.fromarray(keep).filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255
        return out * soft


def _background(spec: Any, W: int, H: int, resolve: Callable[[str], Path], fps: float, start: float,
                end: Optional[float]):
    """Returns (kind, value): transparent | color rgb array | blur radius | image array | video frame iterator."""
    if spec in (None, "transparent", "none"):
        return "transparent", None
    if isinstance(spec, str) and spec.startswith("blur"):
        amount = spec.split(":", 1)[1] if ":" in spec else "25"
        try:
            return "blur", float(amount)
        except ValueError:
            raise MediaError("background 'blur' takes a strength like 'blur:30'.") from None
    if isinstance(spec, str) and not spec.startswith("#") and ("/" in spec or "." in spec):
        path = resolve(spec)
        k = kind_of(path)
        if k == "image":
            with I.load_image(path) as bg:
                bg = I.ImageOps.fit(bg.convert("RGB"), (W, H), Image.LANCZOS)
            return "image", np.asarray(bg, np.float32)
        if k == "video":
            return "video", _looping_frames(path, W, H, fps)
        raise MediaError(f"background {spec!r} is not a picture or video.")
    try:
        rgb = I.parse_color(spec)[:3]
    except Exception:
        raise MediaError("background is 'transparent', a colour ('#112233', 'white'), 'blur' or 'blur:30', "
                         "or the path of a picture or video.") from None
    return "color", np.array(rgb, np.float32)


def _looping_frames(path: Path, W: int, H: int, fps: float):
    info = probe(path)
    vw, vh = int(info["width"]), int(info["height"])
    while True:
        got = False
        for fr in TR.read_frames(path, vw, vh, fps=fps):
            got = True
            yield np.asarray(I.ImageOps.fit(Image.fromarray(fr, "RGB"), (W, H), Image.LANCZOS), np.float32)
        if not got:
            raise MediaError(f"Couldn't read frames from {path.name}.")


def cutout(src: Path, out: Path, *, mask: Any = None, box: Optional[list[float]] = None, background: Any = "transparent",
           start: float = 0.0, end: Optional[float] = None, smooth: float = 0.5, spill: float = 0.0,
           matte_out: Optional[Path] = None, resolve: Callable[[str], Path], crf: int = 18,
           workers: Optional[int] = None) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_video"):
        raise MediaError(f"{src.name} has no picture to cut out.")
    W, H = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 30) or 30.0
    dur = float(info.get("duration") or 0)
    if end is not None and end <= start:
        raise MediaError("end must be after start.")
    if start >= dur > 0:
        raise MediaError(f"start {start}s is past the end of the {dur:.1f}s clip.")
    if not 0 <= smooth < 1:
        raise MediaError("smooth is 0 (none) to 0.95 (very steady edges, slower to follow fast movement).")
    specs = _mask_specs(mask)
    centres = size = None
    if box is not None:
        if len(box) != 4 or box[2] <= 4 or box[3] <= 4:
            raise MediaError("box is [x, y, width, height] in pixels around the subject on the first frame.")
        tr = TR.track_box(src, tuple(float(v) for v in box), start=start, end=end, fps=fps)
        centres, size = tr["centres"], (float(box[2]), float(box[3]))
    matter = Matter(specs, (W, H), resolve, centres, size)
    bg_kind, bg = _background(background, W, H, resolve, fps, start, end)
    transparent = bg_kind == "transparent"
    ext = out.suffix.lower()
    exe = _need(find_tools().ffmpeg, "ffmpeg")

    def encoder(path: Path, pix_in: str, alpha: bool, gray: bool = False) -> subprocess.Popen:
        cmd = [exe, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_in,
               "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-"]
        if info.get("has_audio") and not gray:
            if start:
                cmd += ["-ss", f"{start:.3f}"]
            cmd += ["-i", str(src)]
            if end is not None:
                cmd += ["-t", f"{end - start:.3f}"]
            cmd += ["-map", "0:v", "-map", "1:a:0", "-shortest"]
            cmd += ["-c:a", "libopus" if path.suffix.lower() == ".webm" else ("pcm_s16le" if path.suffix.lower() == ".mov" else "aac")]
        sfx = path.suffix.lower()
        if alpha and sfx == ".webm":
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", str(crf + 12), "-row-mt", "1"]
        elif alpha:
            cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"]
        elif sfx == ".mov":
            cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        else:
            cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        cmd.append(str(path))
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=tempfile.TemporaryFile())

    if transparent and ext not in (".mov", ".webm"):
        raise MediaError("A see-through cutout needs a .mov (ProRes 4444) or .webm (VP9) output.")
    enc = encoder(out, "rgba" if transparent else "rgb24", transparent)
    menc = encoder(matte_out, "gray", False, gray=True) if matte_out else None
    n_workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    prev: Optional[np.ndarray] = None
    count = 0
    coverage = []

    def write(frame: np.ndarray, m: np.ndarray) -> None:
        nonlocal prev, count
        m = m if prev is None else prev * smooth + m * (1 - smooth)
        prev = m
        coverage.append(float((m > 0.5).mean()))
        f = frame.astype(np.float32)
        if spill > 0:  # pull the background's colour cast out of soft edges
            edge = (m > 0.02) & (m < 0.98)
            if edge.any():
                grey = f[edge].mean(-1, keepdims=True)
                f[edge] = f[edge] * (1 - spill) + grey * spill
        a = m[..., None]
        if transparent:
            rgba = np.concatenate([f, a * 255], -1)
            enc.stdin.write(np.clip(rgba + 0.5, 0, 255).astype(np.uint8).tobytes())  # type: ignore[union-attr]
        else:
            if bg_kind == "color":
                back = np.broadcast_to(bg, f.shape)
            elif bg_kind == "image":
                back = bg
            elif bg_kind == "video":
                back = next(bg)
            else:  # blur the original
                back = np.asarray(Image.fromarray(frame, "RGB").filter(ImageFilter.GaussianBlur(bg)), np.float32)
            comp = f * a + back * (1 - a)
            enc.stdin.write(np.clip(comp + 0.5, 0, 255).astype(np.uint8).tobytes())  # type: ignore[union-attr]
        if menc:
            menc.stdin.write(np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8).tobytes())  # type: ignore[union-attr]
        count += 1

    try:
        with ThreadPoolExecutor(n_workers) as pool:
            pending: deque = deque()
            for idx, arr in enumerate(TR.read_frames(src, W, H, start=start, end=end, fps=fps)):
                pending.append((arr, pool.submit(matter.matte, arr, idx)))
                if len(pending) >= n_workers * 2:
                    fr, fut = pending.popleft()
                    write(fr, fut.result())
            while pending:
                fr, fut = pending.popleft()
                write(fr, fut.result())
    except BrokenPipeError:
        pass
    finally:
        bad = []
        for e, p in ((enc, out), (menc, matte_out)):
            if e is None:
                continue
            try:
                e.stdin.close()  # type: ignore[union-attr]
            except BrokenPipeError:
                pass
            if e.wait() != 0:
                e.stderr.seek(0)  # type: ignore[union-attr]
                tail = e.stderr.read().decode("utf-8", "replace").strip().splitlines()[-6:]  # type: ignore[union-attr]
                bad.append(f"{p.name}: " + " / ".join(tail))
    if bad or count == 0:
        raise MediaError("The cutout failed: " + ("; ".join(bad) if bad else "no frames were read."))
    cov = np.array(coverage)
    return {"frames": count, "fps": fps, "tracked": box is not None,
            "subject_percent": {"average": round(float(cov.mean() * 100), 1), "min": round(float(cov.min() * 100), 1),
                                "max": round(float(cov.max() * 100), 1)},
            "empty_frames": int((cov < 0.002).sum())}
