"""HDR colour grading: correct HDR footage in full range and deliver HDR10, HLG or a tone-mapped SDR version.

The normal grade (video_grade) works on 8-bit SDR pictures, which clips and bands HDR. Here every frame is
decoded to 32-bit floating point linear light in Rec.2020, scaled so 1.0 is diffuse white (203 nits, the
ITU reference); highlights above that are kept (a 1000-nit highlight is about 4.9). The corrections then
work like Resolve's HDR palette and ASC CDL, on real light values, and the result is encoded back.

Node operations (all numbers can be keyframed, like video_grade):
- exposure: {"stops"}                                   brighter or darker, in camera stops
- white_balance: {"temperature", "tint"}               -1..1, warmer/cooler and green/magenta
- contrast: {"amount", "pivot"}                         amount 1 = none, around a pivot grey (default 0.18)
- saturation: {"amount"}                                1 = none, 0 = black and white
- cdl: {"slope": [r,g,b], "offset": [r,g,b], "power": [r,g,b], "saturation"}   ASC CDL (gain, lift, gamma)
- lift_gamma_gain: {"lift": [r,g,b], "gamma": [r,g,b], "gain": [r,g,b]}         Resolve-style wheels (0 lift, 1 gamma/gain = none)
- shadows: {"amount"}       -1..1, lifts or crushes the darkest areas only
- highlights: {"amount"}    -1..1, pulls down (negative) or pushes up the bright areas only
- tint_color: {"color": "#rrggbb", "amount"}            wash the image towards a colour
Each node can also have "window" / "qualifier" masks (any image mask, worked out on an SDR view of the
frame) and "mix", exactly like video_grade.

Output: hdr10 (PQ), hlg, or sdr (Rec.709, with highlights rolled off smoothly instead of clipped).
max_nits sets the brightest highlight in the HDR output (default 1000); brighter values roll off into it.
For sdr output it is the brightest light in the source, which is squeezed in just below SDR white.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np
from PIL import Image

from . import frame_engine as FE
from . import image_extra as IX
from .core import MediaError, _need, ffmpeg_has_encoder, ffmpeg_has_filter, find_tools, parse_color, probe

WHITE_NITS = 203.0
LUMA = np.array([0.2627, 0.6780, 0.0593], np.float32)  # Rec.2020
OPS = ("exposure", "white_balance", "contrast", "saturation", "cdl", "lift_gamma_gain", "shadows", "highlights",
       "tint_color")
OUTPUTS = ("hdr10", "hlg", "sdr")


# ------------------------------------------------------------------ colour maths (linear Rec.2020, 1.0 = white)

def _vec(v: Any, default: float, name: str) -> np.ndarray:
    if v is None:
        return np.full(3, default, np.float32)
    if isinstance(v, (int, float)):
        return np.full(3, float(v), np.float32)
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return np.array(v, np.float32)
    raise MediaError(f"{name} is a number or [r, g, b].")


def _num(p: dict, key: str, default: float, lo: float, hi: float, op: str) -> float:
    v = p.get(key, default)
    if not isinstance(v, (int, float)):
        raise MediaError(f"{op}.{key} must be a number.")
    if not lo <= v <= hi:
        raise MediaError(f"{op}.{key} must be between {lo} and {hi}.")
    return float(v)


def luma(x: np.ndarray) -> np.ndarray:
    return x @ LUMA


def apply_op(x: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    kind = op.get("op")
    allowed = {"op"} | {
        "exposure": {"stops"}, "white_balance": {"temperature", "tint"}, "contrast": {"amount", "pivot"},
        "saturation": {"amount"}, "cdl": {"slope", "offset", "power", "saturation"},
        "lift_gamma_gain": {"lift", "gamma", "gain"}, "shadows": {"amount"}, "highlights": {"amount"},
        "tint_color": {"color", "amount"}}.get(kind, set())
    if kind not in OPS:
        raise MediaError(f"Unknown HDR grade op {kind!r}. Options: {', '.join(OPS)}.")
    extra = set(op) - allowed
    if extra:
        raise MediaError(f"{kind} doesn't take {', '.join(sorted(extra))}. It takes {', '.join(sorted(allowed - {'op'}))}.")
    if kind == "exposure":
        return x * np.float32(2.0 ** _num(op, "stops", 0, -8, 8, kind))
    if kind == "white_balance":
        t = _num(op, "temperature", 0, -1, 1, kind)
        g = _num(op, "tint", 0, -1, 1, kind)
        gains = np.array([1 + 0.35 * t, 1 - 0.25 * g, 1 - 0.35 * t], np.float32)
        gains /= float(gains @ LUMA)  # keep brightness
        return x * gains
    if kind == "contrast":
        a = _num(op, "amount", 1, 0.2, 3, kind)
        pv = _num(op, "pivot", 0.18, 0.01, 2, kind)
        y = np.maximum(luma(x), 1e-6)
        ny = pv * (y / pv) ** a
        return x * (ny / y)[..., None]
    if kind == "saturation":
        a = _num(op, "amount", 1, 0, 3, kind)
        y = luma(x)[..., None]
        return y + (x - y) * a
    if kind == "cdl":
        slope = _vec(op.get("slope"), 1.0, "cdl.slope")
        offset = _vec(op.get("offset"), 0.0, "cdl.offset")
        power = _vec(op.get("power"), 1.0, "cdl.power")
        if (slope < 0).any() or (power <= 0).any():
            raise MediaError("cdl slope must be 0 or more and power above 0.")
        out = np.maximum(x * slope + offset, 0) ** power
        sat = op.get("saturation", 1.0)
        if sat != 1.0:
            y = luma(out)[..., None]
            out = y + (out - y) * float(sat)
        return out
    if kind == "lift_gamma_gain":
        lift = _vec(op.get("lift"), 0.0, "lift")
        gamma = _vec(op.get("gamma"), 1.0, "gamma")
        gain = _vec(op.get("gain"), 1.0, "gain")
        if (gamma <= 0).any():
            raise MediaError("gamma values must be above 0.")
        # lift moves the blacks, fading out by diffuse white; highlights above white keep their headroom
        w = np.clip(x, 0, 1)
        out = (x + lift * (1 - w)) * gain
        return np.where(out > 0, np.maximum(out, 0) ** (1 / gamma), out)
    if kind == "shadows":
        a = _num(op, "amount", 0, -1, 1, kind)
        y = np.maximum(luma(x), 1e-6)
        wgt = np.exp(-y / 0.05)  # only the deep end
        ny = y * (1 + a * 1.5 * wgt)
        return x * (ny / y)[..., None]
    if kind == "highlights":
        a = _num(op, "amount", 0, -1, 1, kind)
        y = np.maximum(luma(x), 1e-6)
        wgt = np.clip((np.log2(y) + 1) / 3, 0, 1)  # from half white up to 4x white
        ny = y * 2.0 ** (a * 1.5 * wgt)
        return x * (ny / y)[..., None]
    # tint_color
    c = np.array(parse_color(op.get("color", "#ffffff"))[:3], np.float32) / 255
    c = c ** 2.2
    c /= max(1e-6, float(c @ LUMA))
    a = _num(op, "amount", 0.2, 0, 1, kind)
    return x * (1 - a + a * c)


def rolloff(x: np.ndarray, peak: float, knee: float = 0.7, source_peak: Optional[float] = None) -> np.ndarray:
    """Keep values below knee*peak, then bend smoothly so nothing passes peak (no hard clipping).
    With source_peak, the bend is spread so source_peak lands exactly on peak (extended Reinhard), which
    keeps detail across the whole highlight range when squeezing HDR into SDR."""
    k = knee * peak
    y = np.maximum(luma(x), 1e-6)
    span = peak - k
    if source_peak and source_peak > peak:
        wpt = (source_peak - k) / span
        v = np.maximum(y - k, 0) / span
        ny = np.where(y <= k, y, k + span * np.minimum(v * (1 + v / (wpt * wpt)) / (1 + v), 1.0))
    else:
        ny = np.where(y <= k, y, k + span * (1 - np.exp(-(y - k) / span)))
    out = x * (ny / y)[..., None]
    return np.clip(out, 0, peak)


def sdr_view(x: np.ndarray) -> np.ndarray:
    """A quick 8-bit SDR picture of a linear frame (for masks and previews)."""
    r2020_to_709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
                            np.float32)
    s = np.clip(rolloff(x, 1.0, 0.75) @ r2020_to_709.T, 0, 1)
    s = np.where(s < 0.018, 4.5 * s, 1.099 * s ** 0.45 - 0.099)  # Rec.709 curve
    return (np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ the node stack

class HDRGrade:
    def __init__(self, nodes: list[dict[str, Any]], resolve: Callable[[str], Path]):
        if not isinstance(nodes, list) or not nodes:
            raise MediaError("Give nodes: a list like [{\"operations\": [{\"op\": \"exposure\", \"stops\": 0.5}]}].")
        self.nodes: list[dict[str, Any]] = []
        for i, n in enumerate(nodes):
            if not isinstance(n, dict):
                raise MediaError(f"Node {i + 1} must be an object.")
            extra = set(n) - {"name", "operations", "window", "qualifier", "mix", "enabled"}
            if extra:
                raise MediaError(f"Node {i + 1} doesn't take {', '.join(sorted(extra))} "
                                 "(it takes name, operations, window, qualifier, mix, enabled).")
            FE.check_keyframes(n, f"node {i + 1}")
            for op in n.get("operations", []):
                apply_op(np.zeros((1, 1, 3), np.float32), FE.at_time(op, 0.0))  # validate early
            for key in ("window", "qualifier"):
                if n.get(key) is not None:
                    FE._masks(FE.at_time(n[key], 0.0))
            self.nodes.append(n)
        self.resolve = resolve
        self._static_masks: dict[int, np.ndarray] = {}

    def _mask(self, i: int, node: dict, frame: np.ndarray, t: float) -> Optional[np.ndarray]:
        specs = []
        for key in ("window", "qualifier"):
            if node.get(key) is not None:
                specs.append((key, node[key]))
        if not specs:
            return None
        static = all(key == "window" and not FE.has_keyframes(v)
                     and not any(m.get("kind") in ("subject", "sky", "luminance", "color")
                                 for m in (v if isinstance(v, list) else [v])) for key, v in specs)
        if static and i in self._static_masks:
            return self._static_masks[i]
        im = Image.fromarray(sdr_view(frame), "RGB")
        out = None
        for _, v in specs:
            m = IX.combine_masks(im, FE._masks(FE.at_time(v, t)), self.resolve)
            out = m if out is None else out * m  # window AND qualifier
        if static:
            self._static_masks[i] = out
        return out

    def apply(self, x: np.ndarray, t: float) -> np.ndarray:
        for i, node in enumerate(self.nodes):
            if node.get("enabled", True) is False:
                continue
            n = FE.at_time(node, t)
            y = x
            for op in n.get("operations", []):
                y = apply_op(y, op)
            mix = float(n.get("mix", 1.0))
            m = self._mask(i, node, x, t)
            if m is not None:
                mix_map = (m * mix)[..., None]
                x = x + (y - x) * mix_map
            elif mix != 1.0:
                x = x + (y - x) * mix
            else:
                x = y
        return np.maximum(x, 0).astype(np.float32)


# ------------------------------------------------------------------ decode and encode

def _transfer(info: dict) -> tuple[str, str, str]:
    hdr = info.get("hdr")
    if hdr == "PQ":
        return "smpte2084", "bt2020", "bt2020nc"
    if hdr == "HLG":
        return "arib-std-b67", "bt2020", "bt2020nc"
    return "bt709", "bt709", "bt709"


def read_linear(src: Path, info: dict, *, start: float = 0.0, end: Optional[float] = None,
                fps: Optional[float] = None) -> Iterator[np.ndarray]:
    """Frames as HxWx3 float32 linear Rec.2020 with 1.0 = 203 nits."""
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    W, H = int(info["width"]), int(info["height"])
    tin, pin, mi = _transfer(info)
    vf = (f"zscale=tin={tin}:pin={pin}:min={mi}:rin=tv:t=linear:p=bt2020:npl={WHITE_NITS},format=gbrpf32le")
    if fps:
        vf = f"fps={fps}," + vf
    cmd = [exe, "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - start):.3f}"]
    cmd += ["-vf", vf, "-an", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]
    size = W * H * 3 * 4
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            g, b, r = np.frombuffer(buf, np.float32).reshape(3, H, W)
            yield np.stack([r, g, b], -1)
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.kill()
        proc.wait()


def _encode_cmd(out: Path, W: int, H: int, fps: float, target: str, peak: float, crf: int, src: Path,
                info: dict, start: float, end: Optional[float]) -> list[str]:
    from . import video_ops as V

    exe = _need(find_tools().ffmpeg, "ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gbrpf32le",
           "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-"]
    if info.get("has_audio"):
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(src)]
        if end is not None:
            cmd += ["-t", f"{end - start:.3f}"]
        cmd += ["-map", "0:v", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    if target == "sdr":
        vf = f"zscale=tin=linear:pin=bt2020:npl={WHITE_NITS}:t=bt709:p=bt709:m=bt709:r=tv,format=yuv420p"
        cmd += ["-vf", vf, "-c:v", "libx264", "-crf", str(crf), "-preset", "medium",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    else:
        trc = V.HDR_CODECS[target]
        vf = f"zscale=tin=linear:pin=bt2020:npl={WHITE_NITS}:t={trc}:p=bt2020:m=bt2020nc:r=tv,format=yuv420p10le"
        cmd += ["-vf", vf, "-c:v", "libx265", "-crf", str(crf + 4), "-preset", "medium", "-tag:v", "hvc1"]
        cmd += V.hdr_args(target, peak)
    if out.suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart"]
    return cmd + [str(out)]


def _check_tools(target: str) -> None:
    if not ffmpeg_has_filter("zscale"):
        raise MediaError("HDR grading needs FFmpeg with the zscale filter (zimg). Install a full FFmpeg build.")
    if target != "sdr" and not ffmpeg_has_encoder("libx265"):
        raise MediaError("HDR output needs FFmpeg with libx265.")


def _finish(x: np.ndarray, target: str, peak: float, sdr_source: bool = False) -> np.ndarray:
    if target == "sdr":
        if sdr_source:  # SDR in, SDR out: white stays white, like any SDR grade
            return np.clip(x, 0, 1)
        return rolloff(x, 1.0, 0.75, source_peak=peak / WHITE_NITS)
    return rolloff(x, peak / WHITE_NITS, 0.6)


def render(src: Path, out: Path, nodes: list[dict[str, Any]], resolve: Callable[[str], Path], *,
           output: str = "hdr10", max_nits: float = 1000.0, start: float = 0.0, end: Optional[float] = None,
           crf: int = 18, workers: Optional[int] = None) -> dict[str, Any]:
    if output not in OUTPUTS:
        raise MediaError("output is hdr10, hlg or sdr.")
    if not 400 <= max_nits <= 10000:
        raise MediaError("max_nits must be between 400 and 10000.")
    _check_tools(output)
    info = probe(src)
    if not info.get("has_video"):
        raise MediaError(f"{src.name} has no picture to grade.")
    W, H = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 30) or 30.0
    if end is not None and end <= start:
        raise MediaError("end must be after start.")
    grade = HDRGrade(nodes, resolve)
    sdr_source = not info.get("hdr")
    cmd = _encode_cmd(out, W, H, fps, output, max_nits, crf, src, info, start, end)
    errf = tempfile.TemporaryFile()
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errf)
    n_workers = workers or max(1, min(4, (os.cpu_count() or 2)))
    count = 0
    peak_in = 0.0
    peak_out = 0.0

    def job(x: np.ndarray, t: float) -> bytes:
        y = _finish(grade.apply(x, t), output, max_nits, sdr_source)
        return np.ascontiguousarray(np.stack([y[..., 1], y[..., 2], y[..., 0]])).astype(np.float32).tobytes()

    try:
        with ThreadPoolExecutor(n_workers) as pool:
            pending: deque = deque()
            for idx, x in enumerate(read_linear(src, info, start=start, end=end, fps=fps)):
                if idx % 10 == 0:
                    peak_in = max(peak_in, float(np.percentile(luma(x), 99.9)))
                pending.append(pool.submit(job, x, idx / fps))
                if len(pending) >= n_workers * 2:
                    enc.stdin.write(pending.popleft().result())  # type: ignore[union-attr]
                    count += 1
            while pending:
                enc.stdin.write(pending.popleft().result())  # type: ignore[union-attr]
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
        raise MediaError("Rendering the HDR grade failed" + (":\n" + "\n".join(tail) if tail else " (no frames read)."))
    return {"frames": count, "fps": fps, "source": info.get("hdr") or "SDR", "output_format": output,
            "max_nits": max_nits if output != "sdr" else 100,
            "source_brightest_nits": round(peak_in * WHITE_NITS)}


def preview(src: Path, out: Path, nodes: list[dict[str, Any]], resolve: Callable[[str], Path], t: float,
            *, start: float = 0.0) -> dict[str, Any]:
    """Grade one frame and save an SDR picture of it (highlights rolled off) to check the grade."""
    _check_tools("sdr")
    info = probe(src)
    frame = next(read_linear(src, info, start=start + t, end=start + t + 1.0), None)
    if frame is None:
        raise MediaError(f"No frame at {t}s.")
    grade = HDRGrade(nodes, resolve)
    y = grade.apply(frame, t)
    Image.fromarray(sdr_view(y), "RGB").save(out, quality=90)
    lum = luma(y) * WHITE_NITS
    return {"brightest_nits": round(float(np.percentile(lum, 99.9))), "average_nits": round(float(lum.mean()), 1),
            "above_white_percent": round(float((lum > WHITE_NITS).mean() * 100), 1)}


__all__ = ["render", "preview", "apply_op", "rolloff", "read_linear", "HDRGrade", "OPS", "OUTPUTS", "math"]
