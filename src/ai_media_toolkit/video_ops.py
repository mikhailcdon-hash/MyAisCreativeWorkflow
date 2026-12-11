"""Video operations built on FFmpeg. video_edit chains filter ops into one filtergraph and encodes once."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from PIL import Image
from pydantic import Field, ValidationError

from . import image_ops as I
from .core import MediaError, ffmpeg_capture, ffmpeg_color, ffmpeg_has_filter, parse_color, probe, run_ffmpeg, explain_params

Resolver = Callable[[str], Path]
TmpMaker = Callable[[str], Path]

SDR_FILTER = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
              "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def sdr_version(src: Path, cache_dir: Path) -> Path:
    """HDR video (iPhone HLG, HDR10) looks grey and flat once squeezed into normal video. Make a normal-range
    copy once (kept in the project's cache/ folder) and edit that, so every tool shows the colours people see.
    Non-HDR files come back unchanged. Set AI_MEDIA_KEEP_HDR=1 to skip this."""
    import hashlib
    import os

    src = Path(src)
    if os.environ.get("AI_MEDIA_KEEP_HDR") or src.suffix.lower() not in (".mov", ".mp4", ".m4v", ".mkv", ".webm"):
        return src
    try:
        info = probe(src)
    except MediaError:
        return src
    if not info.get("hdr") or not ffmpeg_has_filter("zscale") or not ffmpeg_has_filter("tonemap"):
        return src
    st = src.stat()
    key = hashlib.sha1(f"{src.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:10]
    out = cache_dir / f"sdr-{key}" / f"{src.stem}.mp4"  # same name as the original, so output names stay clean
    if out.exists() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{src.stem}.part.mp4")
    audio = ["-c:a", "copy"] if info.get("audio_codec") == "aac" else ["-c:a", "aac", "-b:a", "256k"]
    try:
        run_ffmpeg(["-i", str(src), "-map", "0:v:0", "-map", "0:a:0?", "-vf", SDR_FILTER, "-c:v", "libx264",
                    "-crf", "14", "-preset", "medium", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-colorspace", "bt709", *audio, "-movflags", "+faststart", str(part)])
    except MediaError:
        part.unlink(missing_ok=True)
        return src  # an unusual file: edit the original rather than fail
    part.replace(out)
    return out

XFADE_TRANSITIONS = [
    "fade", "fadeblack", "fadewhite", "fadegrays", "dissolve", "wipeleft", "wiperight", "wipeup", "wipedown",
    "wipetl", "wipetr", "wipebl", "wipebr", "slideleft", "slideright", "slideup", "slidedown", "smoothleft",
    "smoothright", "smoothup", "smoothdown", "circlecrop", "rectcrop", "circleopen", "circleclose", "vertopen",
    "vertclose", "horzopen", "horzclose", "distance", "radial", "pixelize", "diagtl", "diagtr", "diagbl", "diagbr",
    "hlslice", "hrslice", "vuslice", "vdslice", "hblur", "squeezeh", "squeezev", "zoomin",
]


def even(n: float) -> int:
    n = int(round(n))
    return n - (n % 2)


def encode_args(out: Path, *, crf: int = 18, preset: str = "medium", audio: bool = True, fps: Optional[float] = None) -> list[str]:
    ext = out.suffix.lower()
    args: list[str] = []
    if ext == ".webm":
        args += ["-c:v", "libvpx-vp9", "-crf", str(min(63, crf + 13)), "-b:v", "0", "-row-mt", "1"]
        if audio:
            args += ["-c:a", "libopus", "-b:a", "160k"]
    elif ext == ".gif":
        raise MediaError("Use video_export with format 'gif' for GIFs.")
    elif ext == ".mov" and preset == "prores":
        args += ["-c:v", "prores_ks", "-profile:v", "3"]
        if audio:
            args += ["-c:a", "pcm_s16le"]
    else:
        from . import hwaccel as HW

        hv = HW.video_args("h264", crf) if ext in (".mp4", ".m4v", ".mov", ".mkv") else None
        args += hv[1] if hv else ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p"]
        if ext in (".mp4", ".m4v", ".mov"):
            args += ["-movflags", "+faststart"]
        if audio:
            args += ["-c:a", "aac", "-b:a", "192k"]
    if fps:
        args += ["-r", str(fps)]
    if not audio:
        args += ["-an"]
    return args + [str(out)]


def anchor_expr(anchor: str, margin: int) -> tuple[str, str]:
    a = anchor.lower()
    x = f"{margin}" if "left" in a else (f"W-w-{margin}" if "right" in a else "(W-w)/2")
    y = f"{margin}" if "top" in a else (f"H-h-{margin}" if "bottom" in a else "(H-h)/2")
    return x, y


# ------------------------------------------------------------------ ops (typed params)

class VCrop(I.Op):
    """Crop by pixels (x,y,width,height) or to an aspect ratio ('9:16' for vertical shorts, '1:1', '16:9')."""
    x: int = 0
    y: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    aspect: Optional[str] = None
    anchor: I.ANCHORS = "center"


class VResize(I.Op):
    """Resize. mode fit (keep ratio inside box), fill (cover + crop), stretch, pad (fit + coloured bars)."""
    width: Optional[int] = None
    height: Optional[int] = None
    mode: Literal["fit", "fill", "stretch", "pad"] = "fit"
    pad_color: I.Color = "black"


class VRotate(I.Op):
    """Rotate clockwise. 90/180/270 are lossless-geometry transposes; other angles rotate with fill colour."""
    degrees: float = 90
    fill: I.Color = "black"


class VFlip(I.Op):
    """Mirror horizontally, vertically or both."""
    direction: Literal["horizontal", "vertical", "both"] = "horizontal"


class VAdjust(I.Op):
    """Colour/tone. brightness, contrast, saturation: -1..1 (0 = none). gamma >1 brightens.
    hue_shift in degrees. temperature -1 (cool) .. 1 (warm)."""
    brightness: float = 0
    contrast: float = 0
    saturation: float = 0
    gamma: float = 1.0
    hue_shift: float = 0
    temperature: float = 0

    _units = I.unit_range("brightness", "contrast", "saturation", "temperature")


class VColorBalance(I.Op):
    """Tint shadows/midtones/highlights: each [r,g,b] in -1..1."""
    shadows: list[float] = [0, 0, 0]
    midtones: list[float] = [0, 0, 0]
    highlights: list[float] = [0, 0, 0]


class VFilter(I.Op):
    """Looks: grayscale, sepia, invert, vintage, noir, warm, cool, cross_process, strong_contrast,
    lighter, darker, teal_orange."""
    name: Literal["grayscale", "sepia", "invert", "vintage", "noir", "warm", "cool", "cross_process",
                  "strong_contrast", "lighter", "darker", "teal_orange"]


class VCurves(I.Op):
    """Tone curve points [[in,out],...] in 0-255 for all channels (rgb) and/or each channel."""
    rgb: Optional[list[list[float]]] = None
    red: Optional[list[list[float]]] = None
    green: Optional[list[list[float]]] = None
    blue: Optional[list[list[float]]] = None


class VLut(I.Op):
    """Apply a .cube 3D LUT colour grade."""
    path: str


class VBlur(I.Op):
    """Gaussian blur (radius ~ sigma in px)."""
    radius: float = 5


class VSharpen(I.Op):
    """Unsharp mask, amount ~0.3-2."""
    amount: float = 0.8


class VDenoise(I.Op):
    """Temporal+spatial denoise (hqdn3d). strength 1-10."""
    strength: float = 4


class VVignette(I.Op):
    """Darken edges. strength 0-1."""
    strength: float = 0.5


class VGrain(I.Op):
    """Animated film grain. amount 0-1."""
    amount: float = 0.2


class VPixelate(I.Op):
    """Mosaic effect, block_size px."""
    block_size: int = 16


class VStabilize(I.Op):
    """Reduce camera shake (deshake filter)."""
    edge: Literal["blank", "original", "clamp", "mirror"] = "mirror"


class VFade(I.Op):
    """Fade from/to colour at the start/end (seconds). Also fades audio unless audio=false."""
    fade_in: float = 0
    fade_out: float = 0
    color: I.Color = "black"
    audio: bool = True


class VFps(I.Op):
    """Change frame rate. smooth: 'none' drops/repeats frames (fast), 'blend' cross-fades neighbouring frames,
    'motion' builds new in-between frames from motion (smoothest, slow to render; good for 24/30 -> 60)."""
    fps: float = Field(30, gt=0, le=240)
    smooth: Literal["none", "blend", "motion"] = "none"


class VText(I.Text):
    """Burn text into the video (all image 'text' styling options) between start and end seconds,
    with optional fade in/out (seconds)."""
    start: float = 0
    end: Optional[float] = None
    fade: float = 0.3


class VOverlay(I.Op):
    """Overlay an image or video (logo, watermark, picture-in-picture) between start and end seconds."""
    path: str
    anchor: I.ANCHORS = "bottom_right"
    x: Optional[int] = None
    y: Optional[int] = None
    margin: int = 32
    width: Optional[int] = None
    width_percent: Optional[float] = None
    opacity: float = 1.0
    start: float = 0
    end: Optional[float] = None
    fade: float = 0
    chroma_key: Optional[I.Color] = Field(None, description="key out this colour from the overlay (green screen)")
    chroma_similarity: float = 0.15


class AVolume(I.Op):
    """Audio volume: db (e.g. -6) or factor (e.g. 0.5)."""
    db: Optional[float] = None
    factor: Optional[float] = None


class AMute(I.Op):
    """Remove the audio track."""


class ANormalize(I.Op):
    """Loudness-normalise (EBU R128). target_lufs: -14 for YouTube/Spotify, -16 podcasts, -23 broadcast."""
    target_lufs: float = -14
    true_peak: float = -1.0


VIDEO_OPS: dict[str, type[I.Op]] = {
    "crop": VCrop, "resize": VResize, "rotate": VRotate, "flip": VFlip, "adjust": VAdjust,
    "color_balance": VColorBalance, "filter": VFilter, "curves": VCurves, "lut": VLut, "blur": VBlur,
    "sharpen": VSharpen, "denoise": VDenoise, "vignette": VVignette, "grain": VGrain, "pixelate": VPixelate,
    "stabilize": VStabilize, "fade": VFade, "fps": VFps, "text": VText, "overlay": VOverlay,
    "volume": AVolume, "mute": AMute, "normalize_audio": ANormalize,
}

_LOOKS = {
    "grayscale": "hue=s=0",
    "sepia": "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
    "invert": "negate",
    "vintage": "curves=preset=vintage",
    "noir": "hue=s=0,eq=contrast=1.5",
    "warm": "colorbalance=rm=0.08:bm=-0.08:rh=0.05:bh=-0.05",
    "cool": "colorbalance=rm=-0.08:bm=0.08:rh=-0.05:bh=0.05",
    "cross_process": "curves=preset=cross_process",
    "strong_contrast": "curves=preset=strong_contrast",
    "lighter": "curves=preset=lighter",
    "darker": "curves=preset=darker",
    "teal_orange": "colorbalance=rs=-0.1:gs=0.02:bs=0.12:rh=0.1:gh=0.02:bh=-0.1,eq=saturation=1.15",
}


def _curve_str(points: list[list[float]]) -> str:
    return " ".join(f"{max(0, min(1, a / 255)):.4f}/{max(0, min(1, b / 255)):.4f}" for a, b in sorted(points))


_FILTER_UNSAFE = set("'\"\\:;,[]=%")


def _filter_safe(p: Path) -> Path:
    """A path that can sit inside an ffmpeg filter option. Paths with quotes, colons, brackets or non-ASCII
    letters (e.g. "Mik's look: warm.cube") can't be escaped reliably there, so small files like LUTs, fonts and
    command lists get a plain-named copy in the temp folder instead."""
    import hashlib
    import shutil
    import tempfile

    p = Path(p)
    text = str(p)
    if text.isascii() and not (_FILTER_UNSAFE & set(text)):
        return p
    st = p.stat()
    key = hashlib.sha1(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
    folder = Path(tempfile.gettempdir()) / "ai-media-toolkit-files"
    folder.mkdir(parents=True, exist_ok=True)
    safe = folder / f"{key}{p.suffix.lower() if p.suffix.isascii() else ''}"
    if not safe.exists():
        part = folder / f".{key}.part"
        shutil.copyfile(p, part)
        part.replace(safe)
    return safe


def _esc_path(p: Path) -> str:
    return str(_filter_safe(Path(p))).replace("\\", "/")


class Graph:
    """Builds an ffmpeg -filter_complex for one main video (+ optional audio) and extra overlay inputs."""

    def __init__(self, src: Path, info: dict[str, Any]):
        self.inputs: list[list[str]] = [["-i", str(src)]]
        self.info = info
        self.w, self.h = int(info.get("width") or 0), int(info.get("height") or 0)
        self.duration = float(info.get("duration") or 0)
        self.fps = float(info.get("fps") or 30) or 30
        self.vchain: list[str] = []
        self.achain: list[str] = []
        self.parts: list[str] = []
        self.vlabel = "0:v"
        self.has_audio = bool(info.get("has_audio"))
        self.n = 0

    def _flush_v(self) -> None:
        if self.vchain:
            self.n += 1
            out = f"v{self.n}"
            self.parts.append(f"[{self.vlabel}]{','.join(self.vchain)}[{out}]")
            self.vlabel, self.vchain = out, []

    def vf(self, f: str) -> None:
        self.vchain.append(f)

    def add_input(self, args: list[str]) -> int:
        self.inputs.append(args)
        return len(self.inputs) - 1

    def overlay(self, idx: int, pre: str, x: str, y: str, start: float, end: Optional[float]) -> None:
        self._flush_v()
        self.n += 1
        ov = f"o{self.n}"
        self.parts.append(f"[{idx}:v]{pre}[{ov}]")
        self.n += 1
        out = f"v{self.n}"
        end_ = end if end is not None else 1e9
        self.parts.append(
            f"[{self.vlabel}][{ov}]overlay=x={x}:y={y}:enable='between(t,{start},{end_})':eof_action=pass:format=auto[{out}]"
        )
        self.vlabel = out

    def build(self) -> tuple[list[str], str, Optional[str]]:
        self._flush_v()
        if self.vlabel == "0:v":
            self.parts.append("[0:v]null[vout]")
        else:
            self.parts[-1] = self.parts[-1].rsplit("[", 1)[0] + "[vout]"
        aout = None
        if self.has_audio:
            if self.achain:
                self.parts.append(f"[0:a]{','.join(self.achain)}[aout]")
                aout = "[aout]"
            else:
                aout = "0:a"
        args: list[str] = []
        for i in self.inputs:
            args += i
        return args, ";".join(self.parts), aout


EXTRA_HANDLERS: dict[type, Callable[..., None]] = {}  # filled by video_extra


def apply_video_op(g: Graph, op: dict[str, Any], resolve: Resolver, tmp: TmpMaker) -> None:
    if not isinstance(op, dict) or "op" not in op:
        raise MediaError(f"Each operation must be an object with an 'op' key, got {op!r}")
    name = op["op"]
    model = VIDEO_OPS.get(name)
    if not model:
        raise MediaError(_unknown_video(name))
    try:
        p = model(**{k: v for k, v in op.items() if k != "op"})
    except ValidationError as e:
        raise MediaError(explain_params("video", name, e, list(model.model_fields))) from None
    handler = EXTRA_HANDLERS.get(type(p))
    if handler:
        handler(g, p, resolve, tmp)
        return

    if isinstance(p, VCrop):
        if p.aspect:
            a, b = (float(v) for v in p.aspect.split(":"))
            t = a / b
            w, h = (even(g.h * t), even(g.h)) if g.w / g.h > t else (even(g.w), even(g.w / t))
            x, y = I.anchor_xy(p.anchor, w, h, g.w, g.h)
        else:
            w, h = even(p.width or g.w - p.x), even(p.height or g.h - p.y)
            x, y = p.x, p.y
        g.vf(f"crop={w}:{h}:{x}:{y}")
        g.w, g.h = w, h
    elif isinstance(p, VResize):
        W, H = p.width, p.height
        if W and not H:
            H = even(g.h * W / g.w)
        if H and not W:
            W = even(g.w * H / g.h)
        if not (W and H):
            raise MediaError("resize needs width and/or height")
        W, H = even(W), even(H)
        if p.mode == "stretch":
            g.vf(f"scale={W}:{H},setsar=1")
        elif p.mode == "fill":
            g.vf(f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1")
        elif p.mode == "pad":
            g.vf(f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={ffmpeg_color(p.pad_color)},setsar=1")
        else:
            r = min(W / g.w, H / g.h)
            W, H = even(g.w * r), even(g.h * r)
            g.vf(f"scale={W}:{H},setsar=1")
        g.w, g.h = W, H
    elif isinstance(p, VRotate):
        d = p.degrees % 360
        if d == 90:
            g.vf("transpose=1"); g.w, g.h = g.h, g.w  # noqa: E702
        elif d == 180:
            g.vf("hflip,vflip")
        elif d == 270:
            g.vf("transpose=2"); g.w, g.h = g.h, g.w  # noqa: E702
        elif d:
            g.vf(f"rotate={math.radians(d)}:fillcolor={ffmpeg_color(p.fill)}")
    elif isinstance(p, VFlip):
        if p.direction in ("horizontal", "both"):
            g.vf("hflip")
        if p.direction in ("vertical", "both"):
            g.vf("vflip")
    elif isinstance(p, VAdjust):
        g.vf(f"eq=brightness={p.brightness * 0.5:.3f}:contrast={1 + p.contrast:.3f}:saturation={1 + p.saturation:.3f}:gamma={p.gamma:.3f}")
        if p.hue_shift:
            g.vf(f"hue=h={p.hue_shift}")
        if p.temperature:
            t = max(-1, min(1, p.temperature)) * 0.15
            g.vf(f"colorbalance=rm={t:.3f}:bm={-t:.3f}:rh={t:.3f}:bh={-t:.3f}")
    elif isinstance(p, VColorBalance):
        s, m, h = p.shadows, p.midtones, p.highlights
        g.vf(f"colorbalance=rs={s[0]}:gs={s[1]}:bs={s[2]}:rm={m[0]}:gm={m[1]}:bm={m[2]}:rh={h[0]}:gh={h[1]}:bh={h[2]}")
    elif isinstance(p, VFilter):
        g.vf(_LOOKS[p.name])
    elif isinstance(p, VCurves):
        parts = []
        for key, pts in (("all", p.rgb), ("r", p.red), ("g", p.green), ("b", p.blue)):
            if pts:
                parts.append(f"{key}='{_curve_str(pts)}'")
        if parts:
            g.vf("curves=" + ":".join(parts))
    elif isinstance(p, VLut):
        g.vf(f"lut3d=file='{_esc_path(resolve(p.path))}'")
    elif isinstance(p, VBlur):
        g.vf(f"gblur=sigma={p.radius}")
    elif isinstance(p, VSharpen):
        g.vf(f"unsharp=5:5:{p.amount}:5:5:0")
    elif isinstance(p, VDenoise):
        s = max(0.5, p.strength)
        g.vf(f"hqdn3d={s}:{s * 0.75}:{s * 1.5}:{s * 1.1}")
    elif isinstance(p, VVignette):
        g.vf(f"vignette=angle={max(0.05, min(1.0, p.strength)) * math.pi / 3:.4f}")
    elif isinstance(p, VGrain):
        g.vf(f"noise=alls={int(max(0, min(1, p.amount)) * 60)}:allf=t+u")
    elif isinstance(p, VPixelate):
        b = max(2, p.block_size)
        g.vf(f"scale=iw/{b}:ih/{b}:flags=bilinear,scale={g.w}:{g.h}:flags=neighbor")
    elif isinstance(p, VStabilize):
        g.vf(f"deshake=edge={p.edge}")
    elif isinstance(p, VFade):
        col = ffmpeg_color(p.color).split("@")[0]
        if p.fade_in:
            g.vf(f"fade=t=in:st=0:d={p.fade_in}:color={col}")
            if p.audio and g.has_audio:
                g.achain.append(f"afade=t=in:st=0:d={p.fade_in}")
        if p.fade_out:
            st = max(0.0, g.duration - p.fade_out)
            g.vf(f"fade=t=out:st={st:.3f}:d={p.fade_out}:color={col}")
            if p.audio and g.has_audio:
                g.achain.append(f"afade=t=out:st={st:.3f}:d={p.fade_out}")
    elif isinstance(p, VFps):
        if p.smooth == "motion" and p.fps > g.fps:
            g.vf(f"minterpolate=fps={p.fps:g}:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
        elif p.smooth == "blend":
            g.vf(f"framerate=fps={p.fps:g}")
        else:
            g.vf(f"fps={p.fps:g}")
        g.fps = p.fps
    elif isinstance(p, VText):
        if getattr(p, "fit", False) and not p.rotation:
            layer = I.fit_text(p, max(16, g.w - 2 * p.margin), max(16, g.h - 2 * p.margin))
        else:
            layer = I.render_text_image(p)
        png = tmp(".png")
        layer.save(png)
        idx = g.add_input(["-framerate", str(g.fps), "-loop", "1", "-i", str(png)])
        pre = "format=rgba"
        end = p.end if p.end is not None else g.duration
        if p.fade > 0:
            pre += f",fade=t=in:st={p.start}:d={p.fade}:alpha=1,fade=t=out:st={max(p.start, end - p.fade):.3f}:d={p.fade}:alpha=1"
        if p.x is not None and p.y is not None:
            x, y = str(p.x), str(p.y)
        else:
            x, y = anchor_expr(p.anchor, p.margin)
        g.overlay(idx, pre, x, y, p.start, end)
    elif isinstance(p, VOverlay):
        src = resolve(p.path)
        tw = p.width or (int(g.w * p.width_percent / 100) if p.width_percent else None)
        is_img = src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
        if is_img:
            idx = g.add_input(["-framerate", str(g.fps), "-loop", "1", "-i", str(src)])
            pre = "format=rgba"
        else:
            idx = g.add_input(["-i", str(src)])
            pre = f"setpts=PTS-STARTPTS+{p.start}/TB,format=rgba"
        if p.chroma_key is not None:
            pre += f",chromakey={ffmpeg_color(p.chroma_key).split('@')[0]}:{p.chroma_similarity}:0.08"
        if tw:
            pre += f",scale={even(tw)}:-2"
        if p.opacity < 1:
            pre += f",colorchannelmixer=aa={max(0, p.opacity):.3f}"
        end = p.end if p.end is not None else g.duration
        if p.fade > 0:
            pre += f",fade=t=in:st={p.start}:d={p.fade}:alpha=1,fade=t=out:st={max(p.start, end - p.fade):.3f}:d={p.fade}:alpha=1"
        x, y = (str(p.x), str(p.y)) if p.x is not None and p.y is not None else anchor_expr(p.anchor, p.margin)
        g.overlay(idx, pre, x, y, p.start, end)
    elif isinstance(p, AVolume):
        if g.has_audio:
            g.achain.append(f"volume={p.db}dB" if p.db is not None else f"volume={p.factor if p.factor is not None else 1}")
    elif isinstance(p, AMute):
        g.has_audio = False
    elif isinstance(p, ANormalize):
        if g.has_audio:
            g.achain.append(f"loudnorm=I={p.target_lufs}:TP={p.true_peak}:LRA=11")


def edit_video(src: Path, out: Path, ops: list[dict[str, Any]], resolve: Resolver, tmp: TmpMaker, *,
               start: Optional[float] = None, end: Optional[float] = None, crf: int = 18,
               preset: str = "medium") -> Path:
    info = probe(src)
    if not info.get("has_video"):
        raise MediaError(f"{src.name} has no video stream.")
    trim_args: list[str] = []
    if start:
        trim_args += ["-ss", str(start)]
    if end is not None:
        trim_args += ["-to", str(end)]
    if start or end is not None:
        info = dict(info)
        info["duration"] = (end if end is not None else float(info.get("duration") or 0)) - (start or 0)
    g = Graph(src, info)
    g.inputs[0] = trim_args + ["-i", str(src)]
    for op in ops:
        apply_video_op(g, op, resolve, tmp)
    in_args, fc, aout = g.build()
    args = in_args + ["-filter_complex", fc, "-map", "[vout]"]
    if aout:
        args += ["-map", aout if aout.startswith("[") else aout]
    run_ffmpeg(args + encode_args(out, crf=crf, preset=preset, audio=bool(aout)))
    return out


# ------------------------------------------------------------------ whole-clip tools

def trim(src: Path, out: Path, start: float, end: Optional[float], duration: Optional[float], fast_copy: bool) -> Path:
    args = ["-ss", str(start)] if start else []
    args += ["-i", str(src)]
    if duration is not None:
        args += ["-t", str(duration)]
    elif end is not None:
        args += ["-t", str(max(0.01, end - start))]
    if fast_copy:
        args += ["-c", "copy", "-avoid_negative_ts", "make_zero", str(out)]
        run_ffmpeg(args)
    else:
        info = probe(src)
        run_ffmpeg(args + encode_args(out, audio=bool(info.get("has_audio"))))
    return out


def atempo_chain(factor: float) -> str:
    parts = []
    f = factor
    while f > 2.0:
        parts.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        parts.append("atempo=0.5")
        f /= 0.5
    parts.append(f"atempo={f:.5f}")
    return ",".join(parts)


def speed(src: Path, out: Path, factor: float, keep_audio: bool, smooth_slowmo: bool) -> Path:
    if factor <= 0:
        raise MediaError("speed factor must be > 0 (0.5 = half speed, 2 = double).")
    info = probe(src)
    vf = f"setpts=PTS/{factor}"
    if smooth_slowmo and factor < 1:
        vf += f",minterpolate=fps={info.get('fps') or 30}:mi_mode=mci"
    args = ["-i", str(src), "-filter:v", vf]
    audio = bool(info.get("has_audio")) and keep_audio
    if audio:
        args += ["-filter:a", atempo_chain(factor)]
    run_ffmpeg(args + encode_args(out, audio=audio))
    return out


def reverse(src: Path, out: Path) -> Path:
    info = probe(src)
    if float(info.get("duration") or 0) > 120:
        raise MediaError("reverse loads the whole clip into memory; trim it under 120 s first.")
    args = ["-i", str(src), "-vf", "reverse"]
    audio = bool(info.get("has_audio"))
    if audio:
        args += ["-af", "areverse"]
    run_ffmpeg(args + encode_args(out, audio=audio))
    return out


def normalize_clip_filters(w: int, h: int, fps: float, fit: str, bg: str = "black") -> str:
    if fit == "fill":
        s = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    else:
        s = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={ffmpeg_color(bg)}"
    return f"{s},setsar=1,fps={fps},format=yuv420p"


def concat(srcs: list[Path], out: Path, *, transition: str = "none", transition_duration: float = 0.5,
           width: Optional[int] = None, height: Optional[int] = None, fps: Optional[float] = None,
           fit: str = "fit", transitions: Optional[list[str]] = None) -> Path:
    if len(srcs) < 1:
        raise MediaError("concat needs at least one input")
    infos = [probe(s) for s in srcs]
    for s, i in zip(srcs, infos):
        if not i.get("has_video"):
            raise MediaError(f"{s.name} has no video; use audio_concat for audio files.")
    W = even(width or infos[0]["width"])
    H = even(height or infos[0]["height"])
    F = fps or infos[0].get("fps") or 30
    args: list[str] = []
    for s in srcs:
        args += ["-i", str(s)]
    parts = []
    durs = [float(i.get("duration") or 0) for i in infos]
    n = len(srcs)
    extra = n
    for k, (i, d) in enumerate(zip(infos, durs)):
        parts.append(f"[{k}:v]{normalize_clip_filters(W, H, F, fit)},settb=AVTB,setpts=PTS-STARTPTS[v{k}]")
        if i.get("has_audio"):
            parts.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo:sample_fmts=fltp,asetpts=PTS-STARTPTS[a{k}]")
        else:
            args += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            parts.append(f"[{extra}:a]aformat=channel_layouts=stereo:sample_fmts=fltp[a{k}]")
            extra += 1
    tlist = transitions or [transition] * (n - 1)
    if n == 1:
        parts.append("[v0]null[vout]")
        parts.append("[a0]anull[aout]")
    elif all(t in ("none", "cut", None) for t in tlist):
        ins = "".join(f"[v{k}][a{k}]" for k in range(n))
        parts.append(f"{ins}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        td = transition_duration
        if any(d <= td * 1.05 for d in durs):
            raise MediaError(f"Every clip must be longer than the transition ({td}s).")
        cur_v, cur_a, offset = "v0", "a0", 0.0
        for k in range(1, n):
            t = tlist[k - 1] or "none"
            this_td = td if t not in ("none", "cut") else 0.04
            xt = t if t not in ("none", "cut") else "fade"
            if xt not in XFADE_TRANSITIONS:
                raise MediaError(f"Unknown transition {t!r}. Options: none, {', '.join(XFADE_TRANSITIONS)}")
            offset += durs[k - 1] - this_td
            nv, na = f"vx{k}", f"ax{k}"
            parts.append(f"[{cur_v}][v{k}]xfade=transition={xt}:duration={this_td}:offset={offset:.3f}[{nv}]")
            parts.append(f"[{cur_a}][a{k}]acrossfade=d={this_td}:c1=tri:c2=tri[{na}]")
            cur_v, cur_a = nv, na
            # account for the overlap in following offsets
            durs[k] = durs[k]
        parts.append(f"[{cur_v}]null[vout]")
        parts.append(f"[{cur_a}]anull[aout]")
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"] + encode_args(out))
    return out


def add_audio(video: Path, audio: Path, out: Path, *, mode: str = "replace", audio_volume: float = 1.0,
              video_volume: float = 1.0, start_at: float = 0.0, loop_audio: bool = False,
              fade_in: float = 0.0, fade_out: float = 0.0, duck: bool = False) -> Path:
    vi = probe(video)
    dur = float(vi.get("duration") or 0)
    args = ["-i", str(video)]
    args += (["-stream_loop", "-1"] if loop_audio else []) + ["-i", str(audio)]
    a = f"[1:a]volume={audio_volume},adelay={int(start_at * 1000)}:all=1"
    if fade_in:
        a += f",afade=t=in:st={start_at}:d={fade_in}"
    if fade_out:
        a += f",afade=t=out:st={max(0, dur - fade_out):.3f}:d={fade_out}"
    a += f",atrim=0:{dur:.3f}"
    parts = [a + "[music]"]
    if mode == "mix" and vi.get("has_audio"):
        parts.append(f"[0:a]volume={video_volume}[orig]")
        if duck:
            parts.append("[orig]asplit=2[orig1][orig2]")
            parts.append("[music][orig2]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[ducked]")
            parts.append("[orig1][ducked]amix=inputs=2:duration=first:normalize=0[aout]")
        else:
            parts.append("[orig][music]amix=inputs=2:duration=first:normalize=0[aout]")
    else:
        parts.append("[music]anull[aout]")
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
                       "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}", str(out)])
    return out


def extract_audio(src: Path, out: Path) -> Path:
    ext = out.suffix.lower()
    codec = {".wav": ["-c:a", "pcm_s16le"], ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"], ".m4a": ["-c:a", "aac", "-b:a", "192k"],
             ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libvorbis", "-q:a", "6"], ".opus": ["-c:a", "libopus"]}.get(ext)
    if not codec:
        raise MediaError("Audio output must be .wav, .mp3, .m4a, .flac, .ogg or .opus")
    if not probe(src).get("has_audio"):
        raise MediaError(f"{src.name} has no audio track.")
    run_ffmpeg(["-i", str(src), "-vn", *codec, str(out)])
    return out


def extract_frames(src: Path, out_dir: Path, *, every_seconds: Optional[float] = None, count: Optional[int] = None,
                   times: Optional[list[float]] = None, fmt: str = "png", width: Optional[int] = None) -> list[Path]:
    info = probe(src)
    dur = float(info.get("duration") or 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = f",scale={even(width)}:-2" if width else ""
    if times is None:
        if count:
            times = [dur * (k + 0.5) / count for k in range(count)]
        elif every_seconds:
            times, t = [], 0.0
            while t < dur and len(times) < 2000:
                times.append(t)
                t += every_seconds
        else:
            times = [0.0]
    outs = []
    for k, t in enumerate(times):
        o = out_dir / f"frame_{k:04d}_{t:08.3f}s.{fmt}"
        run_ffmpeg(["-ss", f"{max(0, min(t, max(0, dur - 0.05))):.3f}", "-i", str(src), "-frames:v", "1",
                    "-vf", f"null{scale}", str(o)])
        outs.append(o)
    return outs


def detect_scenes(src: Path, threshold: float = 0.3) -> list[dict[str, float]]:
    log = ffmpeg_capture(["-i", str(src), "-vf", f"select='gt(scene,{threshold})',showinfo", "-an", "-f", "null", "-"])
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", log)]
    dur = float(probe(src).get("duration") or 0)
    cuts = [0.0] + times + [dur]
    return [{"scene": k + 1, "start": round(a, 3), "end": round(b, 3)} for k, (a, b) in enumerate(zip(cuts, cuts[1:])) if b - a > 0.05]


def export(src: Path, out: Path, *, width: Optional[int] = None, fps: Optional[float] = None, crf: int = 20,
           preset: str = "medium", max_colors: int = 256, start: Optional[float] = None, duration: Optional[float] = None) -> Path:
    info = probe(src)
    pre = (["-ss", str(start)] if start else []) + ["-i", str(src)] + (["-t", str(duration)] if duration else [])
    filt = []
    if width:
        filt.append(f"scale={even(width)}:-2:flags=lanczos")
    if out.suffix.lower() == ".gif":
        f = fps or min(15.0, float(info.get("fps") or 15))
        base = ",".join([f"fps={f}"] + filt)
        run_ffmpeg(pre + ["-filter_complex",
                          f"[0:v]{base},split[a][b];[a]palettegen=max_colors={max_colors}:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a",
                          str(out)])
        return out
    if fps:
        filt.append(f"fps={fps}")
    args = pre + (["-vf", ",".join(filt)] if filt else [])
    run_ffmpeg(args + encode_args(out, crf=crf, preset=preset, audio=bool(info.get("has_audio"))))
    return out


# Delivery and mastering codecs: name -> (default container, video args, audio args, description)
CODECS: dict[str, tuple[str, list[str], list[str], str]] = {
    "h264": (".mp4", ["-c:v", "libx264", "-pix_fmt", "yuv420p"], ["-c:a", "aac", "-b:a", "192k"],
             "H.264, plays everywhere (default)"),
    "h265": (".mp4", ["-c:v", "libx265", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"], ["-c:a", "aac", "-b:a", "192k"],
             "H.265/HEVC, about half the size of H.264 at the same quality; plays on Apple devices"),
    "h265_10bit": (".mp4", ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"],
                   ["-c:a", "aac", "-b:a", "192k"], "10-bit HEVC: smoother gradients, good for graded footage"),
    "av1": (".mp4", ["-c:v", "libsvtav1", "-pix_fmt", "yuv420p10le"], ["-c:a", "libopus", "-b:a", "160k"],
            "AV1, smallest files for the web (YouTube, browsers); slow to encode"),
    "vp9": (".webm", ["-c:v", "libvpx-vp9", "-b:v", "0", "-row-mt", "1"], ["-c:a", "libopus", "-b:a", "160k"],
            "VP9 WebM for browsers"),
    "prores_proxy": (".mov", ["-c:v", "prores_ks", "-profile:v", "0", "-pix_fmt", "yuv422p10le"],
                     ["-c:a", "pcm_s24le"], "ProRes 422 Proxy, light editing proxies"),
    "prores_lt": (".mov", ["-c:v", "prores_ks", "-profile:v", "1", "-pix_fmt", "yuv422p10le"],
                  ["-c:a", "pcm_s24le"], "ProRes 422 LT"),
    "prores_422": (".mov", ["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le"],
                   ["-c:a", "pcm_s24le"], "ProRes 422, the standard editing/mastering codec"),
    "prores_hq": (".mov", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
                  ["-c:a", "pcm_s24le"], "ProRes 422 HQ, high-quality masters"),
    "prores_4444": (".mov", ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"],
                    ["-c:a", "pcm_s24le"], "ProRes 4444, keeps transparency"),
    "prores_4444xq": (".mov", ["-c:v", "prores_ks", "-profile:v", "5", "-pix_fmt", "yuva444p10le"],
                      ["-c:a", "pcm_s24le"], "ProRes 4444 XQ, highest ProRes quality"),
    "dnxhr_lb": (".mov", ["-c:v", "dnxhd", "-profile:v", "dnxhr_lb", "-pix_fmt", "yuv422p"],
                 ["-c:a", "pcm_s24le"], "DNxHR LB (Avid/Resolve proxies)"),
    "dnxhr_sq": (".mov", ["-c:v", "dnxhd", "-profile:v", "dnxhr_sq", "-pix_fmt", "yuv422p"],
                 ["-c:a", "pcm_s24le"], "DNxHR SQ"),
    "dnxhr_hq": (".mov", ["-c:v", "dnxhd", "-profile:v", "dnxhr_hq", "-pix_fmt", "yuv422p"],
                 ["-c:a", "pcm_s24le"], "DNxHR HQ, edit-friendly master for Avid and Resolve"),
    "dnxhr_hqx": (".mov", ["-c:v", "dnxhd", "-profile:v", "dnxhr_hqx", "-pix_fmt", "yuv422p10le"],
                  ["-c:a", "pcm_s24le"], "DNxHR HQX, 10-bit"),
    "dnxhr_444": (".mov", ["-c:v", "dnxhd", "-profile:v", "dnxhr_444", "-pix_fmt", "yuv444p10le"],
                  ["-c:a", "pcm_s24le"], "DNxHR 444, 10-bit full colour"),
    "ffv1": (".mkv", ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slicecrc", "1", "-pix_fmt", "yuv422p10le"],
             ["-c:a", "flac"], "FFV1 lossless, for archiving"),
    "hdr10": (".mp4", ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"],
              ["-c:a", "aac", "-b:a", "192k"], "HDR10 (HEVC 10-bit, PQ, Rec.2020) for YouTube HDR, TVs and phones"),
    "hlg": (".mp4", ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"],
            ["-c:a", "aac", "-b:a", "192k"], "HLG HDR (HEVC 10-bit, Rec.2020), like iPhone HDR video; looks right on SDR screens too"),
}
HDR_CODECS = {"hdr10": "smpte2084", "hlg": "arib-std-b67"}
CODEC_ALIASES = {"hdr": "hdr10", "pq": "hdr10", "hdr10_pq": "hdr10", "hevc_hlg": "hlg", "hevc": "h265", "x265": "h265", "x264": "h264", "avc": "h264", "prores": "prores_422",
                 "prores422": "prores_422", "prores_hq422": "prores_hq", "dnxhr": "dnxhr_hq", "dnxhd": "dnxhr_hq",
                 "lossless": "ffv1", "webm": "vp9"}
CODEC_CONTAINERS = {"h264": {".mp4", ".mov", ".mkv", ".m4v"}, "h265": {".mp4", ".mov", ".mkv"},
                    "h265_10bit": {".mp4", ".mov", ".mkv"}, "av1": {".mp4", ".mkv", ".webm"}, "vp9": {".webm", ".mkv"},
                    "ffv1": {".mkv"}, "hdr10": {".mp4", ".mov", ".mkv"}, "hlg": {".mp4", ".mov", ".mkv"}}


def resolve_codec(name: str) -> str:
    from .core import ffmpeg_has_encoder

    key = CODEC_ALIASES.get(name.lower().replace("-", "_").replace(" ", "_"), name.lower().replace("-", "_").replace(" ", "_"))
    if key not in CODECS:
        raise MediaError(f"Unknown codec {name!r}. Options: " + "; ".join(f"{k} ({v[3]})" for k, v in CODECS.items()))
    enc = CODECS[key][1][1]
    if not ffmpeg_has_encoder(enc):
        alt = {"libsvtav1": "libaom-av1", "libx265": "hevc_videotoolbox"}.get(enc)
        if not (alt and ffmpeg_has_encoder(alt)):
            raise MediaError(f"This FFmpeg can't encode {key} (missing the {enc} encoder). Install a full FFmpeg build "
                             f"(e.g. 'brew install ffmpeg' on a Mac) or pick another codec.")
    return key


def codec_container(key: str, ext: str) -> str:
    """The container to use for a codec, given the extension asked for."""
    ok = CODEC_CONTAINERS.get(key, {".mov", ".mxf"} if key.startswith("dnx") else {".mov"})
    return ext if ext in ok else CODECS[key][0]


def codec_args(key: str, *, crf: int, preset: str, audio: bool) -> list[str]:
    from .core import ffmpeg_has_encoder

    _, vargs, aargs, _ = CODECS[key]
    vargs = list(vargs)
    enc = vargs[1]
    if enc == "libx264":
        vargs += ["-crf", str(crf), "-preset", preset, "-movflags", "+faststart"]
    elif enc == "libx265":
        if ffmpeg_has_encoder("libx265"):
            vargs += ["-crf", str(crf + 4), "-preset", preset, "-x265-params", "log-level=error", "-movflags", "+faststart"]
        else:  # macOS hardware encoder
            vargs[1] = "hevc_videotoolbox"
            vargs += ["-q:v", str(max(1, min(100, 100 - crf * 2))), "-movflags", "+faststart"]
    elif enc == "libsvtav1":
        if ffmpeg_has_encoder("libsvtav1"):
            vargs += ["-crf", str(min(63, crf + 12)), "-preset", "8", "-movflags", "+faststart"]
        else:
            vargs[1] = "libaom-av1"
            vargs += ["-crf", str(min(63, crf + 12)), "-b:v", "0", "-cpu-used", "6", "-row-mt", "1"]
    elif enc == "libvpx-vp9":
        vargs += ["-crf", str(min(63, crf + 13))]
    return vargs + (aargs if audio else ["-an"])


def hdr_filter(info: dict[str, Any], key: str, sdr_white: float = 203.0, peak: float = 1000.0) -> str:
    """zscale chain that turns the source (SDR Rec.709, HLG or PQ) into the HDR signal `key` wants.
    SDR white lands at sdr_white nits (203 is the ITU reference), so SDR clips sit correctly next to HDR ones."""
    if not ffmpeg_has_filter("zscale"):
        raise MediaError("HDR export needs FFmpeg with the zscale filter (zimg). Install a full FFmpeg build.")
    want = HDR_CODECS[key]
    src_hdr = info.get("hdr")
    tin = {"PQ": "smpte2084", "HLG": "arib-std-b67"}.get(src_hdr or "", "bt709")
    pin, mi = ("bt2020", "bt2020nc") if src_hdr else ("bt709", "bt709")
    if tin == want:  # already in that form: keep the signal, just make sure it's tagged and 10-bit
        return f"zscale=tin={tin}:pin={pin}:min={mi}:t={want}:p=bt2020:m=bt2020nc:r=tv,format=yuv420p10le"
    npl = sdr_white if tin == "bt709" else peak
    # one zscale call: splitting it (to linear, then on) fails on untagged clips with "no path between colorspaces"
    return (f"zscale=tin={tin}:pin={pin}:min={mi}:rin=tv:t={want}:p=bt2020:m=bt2020nc:r=tv:npl={npl},"
            "format=yuv420p10le")


def hdr_args(key: str, peak: float = 1000.0) -> list[str]:
    trc = HDR_CODECS[key]
    tags = ["-color_primaries", "bt2020", "-color_trc", trc, "-colorspace", "bt2020nc", "-color_range", "tv"]
    if key == "hdr10":
        x265 = ("hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
                "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)"
                f"L({int(peak * 10000)},1):max-cll={int(peak)},{int(min(peak, 400))}:log-level=error")
    else:
        x265 = "repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error"
    return tags + ["-x265-params", x265]


def export_codec(src: Path, out: Path, key: str, *, width: Optional[int] = None, fps: Optional[float] = None,
                 crf: int = 20, preset: str = "medium", start: Optional[float] = None,
                 duration: Optional[float] = None, sdr_white: float = 203.0, hardware: Optional[str] = "off",
                 report: Optional[dict] = None) -> Path:
    """Encode with a delivery/mastering codec. hardware auto|on|off uses the graphics card for
    h264/h265/av1 when it works. `report` (a dict) is filled with the encoder used."""
    info = probe(src)
    pre = (["-ss", str(start)] if start else []) + ["-i", str(src)] + (["-t", str(duration)] if duration else [])
    filt = []
    if key in HDR_CODECS:
        from .core import ffmpeg_has_encoder

        if not ffmpeg_has_encoder("libx265"):
            raise MediaError("HDR export needs FFmpeg with libx265.")
        filt.append(hdr_filter(info, key, sdr_white))
    if width:
        filt.append(f"scale={even(width)}:-2:flags=lanczos")
    if fps:
        filt.append(f"fps={fps}")
    if key.startswith("dnxhr"):
        # DNxHR wants even sizes; most tools also expect square pixels
        filt.append("scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1")
    args = pre + (["-vf", ",".join(filt)] if filt else [])
    args += ["-map", "0:v:0"] + (["-map", "0:a:0"] if info.get("has_audio") else [])
    cargs = codec_args(key, crf=crf, preset=preset, audio=bool(info.get("has_audio")))
    if key in HDR_CODECS:  # replace the generic x265 params with the HDR signalling
        if "-x265-params" in cargs:
            i = cargs.index("-x265-params")
            del cargs[i:i + 2]
        cargs = cargs[:cargs.index("-c:a")] + hdr_args(key) + cargs[cargs.index("-c:a"):] if "-c:a" in cargs \
            else cargs + hdr_args(key)
    encoder = cargs[cargs.index("-c:v") + 1]
    if key not in HDR_CODECS:
        from . import hwaccel as HW

        hv = HW.video_args(key, crf, hardware)
        if hv:
            encoder, vargs = hv
            tail = cargs[cargs.index("-c:a"):] if "-c:a" in cargs else (["-an"] if "-an" in cargs else [])
            box = ["-movflags", "+faststart"] if out.suffix.lower() in (".mp4", ".mov", ".m4v") else []
            cargs = vargs + box + tail
    if report is not None:
        report["encoder"] = encoder
        report["gpu"] = encoder.split("_")[-1] in ("videotoolbox", "nvenc", "qsv", "amf")
    run_ffmpeg(args + cargs + [str(out)])
    return out


def stack(srcs: list[Path], out: Path, layout: str = "horizontal", height: int = 720, columns: int = 2) -> Path:
    infos = [probe(s) for s in srcs]
    args: list[str] = []
    for s in srcs:
        args += ["-i", str(s)]
    H = even(height)
    parts = [f"[{k}:v]scale=-2:{H},setsar=1,fps=30,format=yuv420p[s{k}]" for k in range(len(srcs))]
    labels = "".join(f"[s{k}]" for k in range(len(srcs)))
    n = len(srcs)
    if layout == "horizontal":
        parts.append(f"{labels}hstack=inputs={n}[vout]" if n > 1 else "[s0]null[vout]")
    elif layout == "vertical":
        parts = [f"[{k}:v]scale={even(height * 16 / 9)}:-2,setsar=1,fps=30,format=yuv420p[s{k}]" for k in range(n)]
        parts.append(f"{labels}vstack=inputs={n}[vout]" if n > 1 else "[s0]null[vout]")
    else:
        cw, ch = even(height * 16 / 9 / columns), even(height / math.ceil(n / columns))
        parts = [f"[{k}:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,format=yuv420p[s{k}]" for k in range(n)]
        layout_s = "|".join(f"{(k % columns) * cw}_{(k // columns) * ch}" for k in range(n))
        parts.append(f"{labels}xstack=inputs={n}:layout={layout_s}:fill=black[vout]")
    amap: list[str] = []
    first_a = next((k for k, i in enumerate(infos) if i.get("has_audio")), None)
    if first_a is not None:
        amap = ["-map", f"{first_a}:a"]
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "[vout]", *amap, "-shortest"]
               + encode_args(out, audio=bool(amap)))
    return out


def green_screen(fg: Path, bg: Path, out: Path, *, color: Any = "#00ff00", similarity: float = 0.15,
                 blend: float = 0.08, fit: str = "fill") -> Path:
    fi = probe(fg)
    W, H = even(fi["width"]), even(fi["height"])
    dur = float(fi.get("duration") or 0)
    bg_is_img = bg.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    args = ["-i", str(fg)] + (["-loop", "1", "-t", f"{dur:.3f}", "-i", str(bg)] if bg_is_img else ["-stream_loop", "-1", "-i", str(bg)])
    key = ffmpeg_color(color).split("@")[0]
    fc = (f"[1:v]{normalize_clip_filters(W, H, fi.get('fps') or 30, fit)}[bg];"
          f"[0:v]chromakey={key}:{similarity}:{blend},despill=type=green[fg];"
          f"[bg][fg]overlay=0:0:shortest=1,format=yuv420p[vout]")
    amap = ["-map", "0:a"] if fi.get("has_audio") else []
    run_ffmpeg(args + ["-filter_complex", fc, "-map", "[vout]", *amap, "-t", f"{dur:.3f}"] + encode_args(out, audio=bool(amap)))
    return out


def split(src: Path, out_dir: Path, stem: str, times: Optional[list[float]] = None, every: Optional[float] = None) -> list[Path]:
    dur = float(probe(src).get("duration") or 0)
    if every:
        times = [every * k for k in range(1, int(dur / every) + 1) if every * k < dur - 0.05]
    cuts = [0.0] + sorted(t for t in (times or []) if 0 < t < dur) + [dur]
    outs = []
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        o = out_dir / f"{stem}.part{k + 1:02d}{src.suffix if src.suffix.lower() in ('.mp4', '.mov', '.mkv', '.webm') else '.mp4'}"
        trim(src, o, a, b, None, fast_copy=False)
        outs.append(o)
    return outs


# ------------------------------------------------------------------ images -> video, Ken Burns

def still_clip(image: Path, out: Path, *, duration: float, width: int, height: int, fps: float,
               ken_burns: Optional[str] = None, zoom: float = 1.15, fit: str = "fill", background: Any = "black") -> Path:
    """Turn one image into a clip. ken_burns: zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down, or None."""
    import subprocess

    from .core import find_tools

    im = I.load_image(image).convert("RGB")
    W, H = even(width), even(height)
    frames = max(1, int(round(duration * fps)))
    # fit/fill the image to a canvas slightly bigger than output so we can move inside it
    over = zoom if ken_burns else 1.0
    cw, ch = int(W * over) + 2, int(H * over) + 2
    if fit == "fill":
        base = I.ImageOps.fit(im, (cw, ch), Image.LANCZOS)
    else:
        r = min(cw / im.width, ch / im.height)
        rs = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))), Image.LANCZOS)
        base = Image.new("RGB", (cw, ch), parse_color(background)[:3])
        base.paste(rs, ((cw - rs.width) // 2, (ch - rs.height) // 2))
    exe = find_tools().ffmpeg
    if not exe:
        raise MediaError("ffmpeg not found")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(frames):
            t = f / max(1, frames - 1)
            t = t * t * (3 - 2 * t)  # smoothstep
            if not ken_burns:
                box = ((cw - W) / 2, (ch - H) / 2, (cw - W) / 2 + W, (ch - H) / 2 + H)
            else:
                if ken_burns in ("zoom_in", "zoom_out"):
                    z = (1 + (over - 1) * t) if ken_burns == "zoom_in" else (over - (over - 1) * t)
                    bw, bh = cw / z, ch / z
                    box = ((cw - bw) / 2, (ch - bh) / 2, (cw + bw) / 2, (ch + bh) / 2)
                else:
                    dx, dy = cw - W, ch - H
                    x = {"pan_left": dx * (1 - t), "pan_right": dx * t}.get(ken_burns, dx / 2)
                    y = {"pan_up": dy * (1 - t), "pan_down": dy * t}.get(ken_burns, dy / 2)
                    box = (x, y, x + W, y + H)
            frame = base.resize((W, H), Image.BICUBIC, box=box)
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
        assert proc.stdin is not None
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        if proc.wait() != 0:
            raise MediaError("ffmpeg failed while encoding frames: " + err[-500:])
    finally:
        if proc.poll() is None:
            proc.kill()
    return out


def slideshow(images: list[Path], out: Path, tmp: TmpMaker, *, duration: float = 3.0, durations: Optional[list[float]] = None,
              width: int = 1920, height: int = 1080, fps: float = 30, transition: str = "fade",
              transition_duration: float = 0.6, ken_burns: Optional[str] = "auto", fit: str = "fill",
              audio: Optional[Path] = None) -> Path:
    clips = []
    cycle = ["zoom_in", "pan_right", "zoom_out", "pan_left"]
    for k, img in enumerate(images):
        d = (durations[k] if durations and k < len(durations) else duration)
        d_clip = d + (transition_duration if transition not in ("none", "cut") and k < len(images) - 1 else 0)
        kb = cycle[k % len(cycle)] if ken_burns == "auto" else ken_burns
        c = tmp(".mp4")
        still_clip(img, c, duration=d_clip, width=width, height=height, fps=fps, ken_burns=kb, fit=fit)
        clips.append(c)
    if audio is None:
        return concat(clips, out, transition=transition, transition_duration=transition_duration, fps=fps)
    mid = tmp(".mp4")
    concat(clips, mid, transition=transition, transition_duration=transition_duration, fps=fps)
    return add_audio(mid, audio, out, mode="replace", fade_out=1.0)


# ------------------------------------------------------------------ subtitles

def parse_srt(text: str) -> list[dict[str, Any]]:
    cues = []
    for block in re.split(r"\n\s*\n", text.strip().replace("\r\n", "\n")):
        lines = block.strip().splitlines()
        tl = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if tl is None:
            continue
        a, b = (x.strip() for x in lines[tl].split("-->"))
        cues.append({"start": _srt_time(a), "end": _srt_time(b.split()[0]), "text": "\n".join(lines[tl + 1:])})
    return cues


def _srt_time(s: str) -> float:
    h, m, rest = s.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def _fmt_srt(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def to_srt(cues: list[dict[str, Any]]) -> str:
    return "\n".join(f"{k + 1}\n{_fmt_srt(c['start'])} --> {_fmt_srt(c['end'])}\n{c['text']}\n" for k, c in enumerate(cues))


def subtitles(src: Path, out: Path, cues: list[dict[str, Any]], tmp: TmpMaker, resolve: Resolver, *, burn: bool = True,
              style: Optional[dict[str, Any]] = None) -> Path:
    if not cues:
        raise MediaError("No subtitle cues given.")
    if not burn:
        srt = tmp(".srt")
        srt.write_text(to_srt(cues), encoding="utf-8")
        info = probe(src)
        codec = "mov_text" if out.suffix.lower() in (".mp4", ".mov", ".m4v") else "srt"
        run_ffmpeg(["-i", str(src), "-i", str(srt), "-map", "0:v", *(["-map", "0:a"] if info.get("has_audio") else []),
                    "-map", "1:s", "-c:v", "copy", "-c:a", "copy", "-c:s", codec, "-metadata:s:s:0", "language=eng", str(out)])
        return out
    st = {"size": 44, "color": "white", "stroke_width": 3, "stroke_color": "black", "anchor": "bottom",
          "margin": 60, "fade": 0.1, "max_width": None}
    st.update(style or {})
    info = probe(src)
    if st.get("max_width") is None:
        st["max_width"] = int((info.get("width") or 1280) * 0.85)
    ops = [dict(op="text", text=c["text"], start=c["start"], end=c["end"], **st) for c in cues]
    if len(ops) > 60:
        # large files: chunk to keep the filtergraph manageable
        cur = src
        for i in range(0, len(ops), 60):
            nxt = tmp(".mp4") if i + 60 < len(ops) else out
            edit_video(cur, nxt, ops[i:i + 60], resolve, tmp)
            cur = nxt
        return out
    return edit_video(src, out, ops, resolve, tmp)


def timeline_json_schema_hint() -> str:
    return json.dumps({
        "width": 1920, "height": 1080, "fps": 30, "fit": "fill",
        "clips": [{"path": "a.mp4", "start": 2.0, "end": 6.0, "operations": [{"op": "filter", "name": "warm"}],
                   "transition": "fade", "transition_duration": 0.5, "volume": 1.0},
                  {"path": "photo.jpg", "duration": 3, "ken_burns": "zoom_in"}],
        "text": [{"text": "Title", "start": 0, "end": 3, "size": 96, "anchor": "center", "fade": 0.5}],
        "overlays": [{"path": "logo.png", "anchor": "top_right", "width": 160, "opacity": 0.8}],
        "audio": [{"path": "music.mp3", "start": 0, "volume": 0.6, "fade_in": 1, "fade_out": 2}],
        "keep_clip_audio": True,
    }, indent=1)


from . import video_extra  # noqa: E402,F401  (registers more ops)
from . import lut_tools  # noqa: E402,F401  (registers color_ops)


def _unknown_video(name):
    from .core import unknown_op_message
    from . import audio_ops as _A, image_ops as _I, video_ops as _V

    others = {"image": list(_I.IMAGE_OPS), "video": list(_V.VIDEO_OPS), "audio": list(_A.AUDIO_OPS)}
    others.pop("video")
    return unknown_op_message("video", name, list(VIDEO_OPS), others)
