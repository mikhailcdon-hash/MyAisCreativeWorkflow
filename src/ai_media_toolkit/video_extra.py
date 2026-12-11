"""More video operations (registered into video_ops.VIDEO_OPS) and whole-clip tools:
reframe, zoom, shake, glow, chromatic aberration, glitch, VHS, HSL, split tone, white balance,
motion blur, trails, edges, posterize, mirror, letterbox, redact, timecode, progress bar,
two-pass stabilisation; freeze frame, loop/boomerang, speed ramp, thumbnails."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from . import image_ops as I
from . import video_ops as V
from .core import MediaError, ffmpeg_color, ffmpeg_has_filter, find_font, parse_color, probe, run_ffmpeg

Handler = Callable[[V.Graph, Any, V.Resolver, V.TmpMaker], None]
HANDLERS: dict[type, Handler] = V.EXTRA_HANDLERS


def _register(name: str, model: type[I.Op], fn: Handler) -> None:
    V.VIDEO_OPS[name] = model
    HANDLERS[model] = fn


def _complex(g: V.Graph, body: Callable[[str, str], str]) -> None:
    """Add a multi-branch filter step: body(in_label, out_label) returns filtergraph text."""
    g._flush_v()
    g.n += 1
    out = f"v{g.n}"
    g.parts.append(body(g.vlabel, out))
    g.vlabel = out


def _uid(g: V.Graph) -> str:
    g.n += 1
    return f"x{g.n}"


def _aspect(a: str) -> float:
    try:
        x, y = a.replace("x", ":").split(":")
        r = float(x) / float(y)
        assert r > 0
        return r
    except Exception:  # noqa: BLE001
        raise MediaError(f"Bad aspect {a!r}; use e.g. '9:16'") from None


# ---------------------------------------------------------------- framing

class VReframe(I.Op):
    """Change aspect ratio for another platform (e.g. 16:9 -> 9:16 for Shorts/Reels/TikTok).
    mode blur: whole frame over a blurred, enlarged copy; crop: fill the frame (focus 0-1 picks which
    part of the width/height to keep, 0.5 = centre); pad: bars in pad_color.
    Give aspect, or width and height."""
    aspect: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    mode: Literal["blur", "crop", "pad"] = "blur"
    focus: float = 0.5
    blur: float = 30
    pad_color: I.Color = "black"


def _reframe(g, p: VReframe, resolve, tmp):
    if p.width and p.height:
        W, H = V.even(p.width), V.even(p.height)
    elif p.aspect:
        r = _aspect(p.aspect)
        area = g.w * g.h  # keep roughly the same number of pixels as the source
        W = V.even(math.sqrt(area * r))
        H = V.even(W / r)
    else:
        raise MediaError("reframe needs aspect or width and height")
    f = max(0.0, min(1.0, p.focus))
    if p.mode == "crop":
        g.vf(f"scale={W}:{H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{H}:(iw-{W})*{f:.3f}:(ih-{H})*{f:.3f},setsar=1")
    elif p.mode == "pad":
        g.vf(f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:"
             f"color={ffmpeg_color(p.pad_color)},setsar=1")
    else:
        a, b = _uid(g), _uid(g)
        sig = max(1.0, p.blur)
        _complex(g, lambda i, o: (
            f"[{i}]split[{a}][{b}];"
            f"[{a}]scale={W // 4 * 2}:{H // 4 * 2}:force_original_aspect_ratio=increase,crop={W // 4 * 2}:{H // 4 * 2},"
            f"gblur=sigma={sig / 2:.1f},eq=brightness=-0.08,scale={W}:{H},setsar=1[{a}b];"
            f"[{b}]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[{b}f];"
            f"[{a}b][{b}f]overlay=(W-w)/2:(H-h)/2[{o}]"))
    g.w, g.h = W, H


class VZoom(I.Op):
    """Punch-in / slow push. zoom_from -> zoom_to (1 = full frame, 1.5 = 150%) between start and end
    seconds (end default = clip end), centred on focus_x, focus_y (0-1). ease: linear or smooth."""
    zoom_from: float = 1.0
    zoom_to: float = 1.3
    start: float = 0
    end: Optional[float] = None
    focus_x: float = 0.5
    focus_y: float = 0.5
    ease: Literal["linear", "smooth"] = "smooth"


def _zoom(g, p: VZoom, resolve, tmp):
    end = p.end if p.end is not None else max(p.start + 0.01, g.duration)
    span = max(0.01, end - p.start)
    k = f"clip((it-{p.start})/{span:.4f},0,1)"
    if p.ease == "smooth":
        k = f"({k})*({k})*(3-2*({k}))"
    z = f"({p.zoom_from}+({p.zoom_to}-{p.zoom_from})*{k})"
    fx, fy = max(0.0, min(1.0, p.focus_x)), max(0.0, min(1.0, p.focus_y))
    W, H = g.w, g.h
    # upscale first so the moving crop doesn't jitter by whole pixels
    g.vf(f"scale={W * 2}:{H * 2}:flags=bicubic,zoompan=z='max(1,{z})':"
         f"x='clip(iw*{fx}-iw/zoom/2,0,iw-iw/zoom)':y='clip(ih*{fy}-ih/zoom/2,0,ih-ih/zoom)':"
         f"d=1:s={W}x{H}:fps={g.fps:g},setsar=1")


class VShake(I.Op):
    """Camera-shake effect (handheld, impact, earthquake). amount px, speed (shakes per second),
    between start and end seconds (default whole clip)."""
    amount: float = 12
    speed: float = 6
    start: float = 0
    end: Optional[float] = None


def _shake(g, p: VShake, resolve, tmp):
    a = max(1, int(p.amount))
    end = p.end if p.end is not None else 1e9
    on = f"between(t,{p.start},{end})"
    s = p.speed * 2 * math.pi
    g.vf(f"pad=iw+{4 * a}:ih+{4 * a}:{2 * a}:{2 * a}:color=black,"
         f"crop={g.w}:{g.h}:x='{2 * a}+{on}*{a}*(sin({s:.3f}*t)+0.5*sin({s * 2.3:.3f}*t+1))':"
         f"y='{2 * a}+{on}*{a}*(cos({s * 1.3:.3f}*t)+0.5*sin({s * 1.7:.3f}*t+2))'")


class VMirror(I.Op):
    """Symmetry: left half mirrored onto the right (mode left), right, top, bottom."""
    mode: Literal["left", "right", "top", "bottom"] = "left"


def _mirror(g, p: VMirror, resolve, tmp):
    a, b = _uid(g), _uid(g)
    hw, hh = V.even(g.w / 2), V.even(g.h / 2)
    if p.mode in ("left", "right"):
        x = 0 if p.mode == "left" else g.w - hw
        stack = (f"[{a}c][{a}m]hstack" if p.mode == "left" else f"[{a}m][{a}c]hstack")
        _complex(g, lambda i, o: f"[{i}]crop={hw}:{g.h}:{x}:0,split[{a}c][{b}];[{b}]hflip[{a}m];{stack},scale={g.w}:{g.h}[{o}]")
    else:
        y = 0 if p.mode == "top" else g.h - hh
        stack = (f"[{a}c][{a}m]vstack" if p.mode == "top" else f"[{a}m][{a}c]vstack")
        _complex(g, lambda i, o: f"[{i}]crop={g.w}:{hh}:0:{y},split[{a}c][{b}];[{b}]vflip[{a}m];{stack},scale={g.w}:{g.h}[{o}]")


class VLetterbox(I.Op):
    """Cinematic black bars to a wide aspect (default 2.39:1) without changing the frame size."""
    aspect: str = "2.39:1"
    color: I.Color = "black"


def _letterbox(g, p: VLetterbox, resolve, tmp):
    r = _aspect(p.aspect)
    if g.w / g.h >= r:
        return
    bar = int((g.h - g.w / r) / 2)
    c = ffmpeg_color(p.color)
    g.vf(f"drawbox=x=0:y=0:w=iw:h={bar}:color={c}:t=fill,drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color={c}:t=fill")


# ---------------------------------------------------------------- colour

_HSL_BANDS = {"reds": "r", "yellows": "y", "greens": "g", "aquas": "c", "blues": "b", "magentas": "m"}


class VHSLBand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hue: float = Field(0, description="degrees -60..60")
    saturation: float = Field(0, description="-1..1")
    lightness: float = Field(0, description="-1..1")


class VHSL(I.Op):
    """Per-colour HSL mixer: reds, yellows, greens, aquas, blues, magentas, each {hue, saturation, lightness}."""
    reds: Optional[VHSLBand] = None
    yellows: Optional[VHSLBand] = None
    greens: Optional[VHSLBand] = None
    aquas: Optional[VHSLBand] = None
    blues: Optional[VHSLBand] = None
    magentas: Optional[VHSLBand] = None


def _hsl(g, p: VHSL, resolve, tmp):
    for name, c in _HSL_BANDS.items():
        band = getattr(p, name)
        if band is None:
            continue
        if not ffmpeg_has_filter("huesaturation"):
            raise MediaError("Your FFmpeg is missing the 'huesaturation' filter (FFmpeg 5.1+ needed for video hsl).")
        g.vf(f"huesaturation=hue={band.hue:.2f}:saturation={max(-1, min(1, band.saturation)):.3f}:"
             f"intensity={max(-1, min(1, band.lightness)) * 0.5:.3f}:colors={c}:strength=1")


class VSplitTone(I.Op):
    """Tint shadows and highlights with two colours (teal & orange etc.). amount 0-1."""
    shadows: I.Color = "#1f6f8b"
    highlights: I.Color = "#f4a259"
    amount: float = 0.35


def _split_tone(g, p: VSplitTone, resolve, tmp):
    a = max(0.0, min(1.0, p.amount)) * 0.6

    def t(c):
        r, gg, b = (v / 255 for v in parse_color(c)[:3])
        m = (r + gg + b) / 3
        return [(r - m) * a, (gg - m) * a, (b - m) * a]

    s, h = t(p.shadows), t(p.highlights)
    g.vf(f"colorbalance=rs={s[0]:.3f}:gs={s[1]:.3f}:bs={s[2]:.3f}:rh={h[0]:.3f}:gh={h[1]:.3f}:bh={h[2]:.3f}")


class VWhiteBalance(I.Op):
    """Set colour temperature in Kelvin (lower = warmer correction for blue footage; 6500 = neutral)."""
    temperature: int = 6500
    mix: float = 1.0


def _white_balance(g, p: VWhiteBalance, resolve, tmp):
    g.vf(f"colortemperature=temperature={max(1000, min(40000, p.temperature))}:mix={max(0.0, min(1.0, p.mix))}")


class VPosterize(I.Op):
    """Reduce to a few colour levels per channel (2-16) for a graphic, comic look."""
    levels: int = 4


def _posterize(g, p: VPosterize, resolve, tmp):
    n = max(2, min(64, p.levels))
    step = 256 / n
    e = f"floor(val/{step:.3f})*{step:.3f}+{step / 2:.3f}"
    g.vf(f"lutrgb=r='{e}':g='{e}':b='{e}'")


# ---------------------------------------------------------------- effects

class VGlow(I.Op):
    """Soft dreamy glow / bloom. radius (blur sigma), amount 0-1."""
    radius: float = 20
    amount: float = 0.5


def _glow(g, p: VGlow, resolve, tmp):
    a, b = _uid(g), _uid(g)
    op = max(0.0, min(1.0, p.amount))
    _complex(g, lambda i, o: f"[{i}]format=gbrp,split[{a}][{b}];[{b}]gblur=sigma={max(1, p.radius)}[{b}g];"
                             f"[{a}][{b}g]blend=all_mode=screen:all_opacity={op:.3f},format=yuv420p[{o}]")


class VChromatic(I.Op):
    """RGB split / chromatic aberration, amount px."""
    amount: int = 6


def _chromatic(g, p: VChromatic, resolve, tmp):
    n = max(1, int(p.amount))
    g.vf(f"rgbashift=rh=-{n}:bh={n}:edge=smear")


class VGlitch(I.Op):
    """Digital glitch: RGB split, noise bursts and jitter. amount 0-1."""
    amount: float = 0.5


def _glitch(g, p: VGlitch, resolve, tmp):
    a = max(0.0, min(1.0, p.amount))
    n = max(1, int(4 + 14 * a))
    j = max(1, int(g.w * 0.02 * a))
    g.vf(f"rgbashift=rh=-{n}:bh={n}:rv={n // 3}:edge=smear,noise=alls={int(10 + 40 * a)}:allf=t,"
         f"pad=iw+{2 * j}:ih:{j}:0,crop={g.w}:{g.h}:x='{j}+{j}*gt(random(1),{1 - 0.3 * a:.3f})*(random(2)*2-1)':y=0")


class VVhs(I.Op):
    """Retro VHS tape look: colour bleed, softness, noise, washed colours, scan lines."""
    amount: float = 0.7


def _vhs(g, p: VVhs, resolve, tmp):
    a = max(0.0, min(1.0, p.amount))
    g.vf(f"rgbashift=rh={int(2 + 4 * a)}:bh=-{int(1 + 2 * a)}:edge=smear,gblur=sigma={0.5 + a:.2f}:sigmaV=0.2,"
         f"eq=saturation={1 - 0.35 * a:.2f}:contrast={1 - 0.1 * a:.2f}:gamma=1.05,noise=alls={int(8 + 20 * a)}:allf=t,"
         f"drawgrid=w=iw:h=3:t=1:color=black@{0.12 * a:.3f},vignette=PI/5")


class VMotionBlur(I.Op):
    """Blend neighbouring frames for motion blur (frames 2-10)."""
    frames: int = 4


def _motion_blur(g, p: VMotionBlur, resolve, tmp):
    g.vf(f"tmix=frames={max(2, min(10, p.frames))}")


class VTrails(I.Op):
    """Ghosting light trails behind moving bright objects. decay 0.9-0.99."""
    decay: float = 0.95


def _trails(g, p: VTrails, resolve, tmp):
    g.vf(f"lagfun=decay={max(0.5, min(0.999, p.decay))}")


class VEdges(I.Op):
    """Edge-detect / sketch look. style: colormix (coloured lines), canny (white lines on black),
    sketch (dark lines on white)."""
    style: Literal["colormix", "canny", "sketch"] = "colormix"


def _edges(g, p: VEdges, resolve, tmp):
    if p.style == "colormix":
        g.vf("edgedetect=mode=colormix:high=0.1:low=0.05")
    elif p.style == "canny":
        g.vf("edgedetect=mode=canny")
    else:
        g.vf("edgedetect=mode=canny,negate")


class VRegion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int
    y: int
    width: int
    height: int
    start: float = 0
    end: Optional[float] = None


class VRedact(I.Op):
    """Blur or pixelate boxes (faces, licence plates, screens), optionally only between start/end seconds.
    style blur | pixelate | solid."""
    regions: list[VRegion] = Field(..., min_length=1)
    style: Literal["blur", "pixelate", "solid"] = "blur"
    strength: float = 1.0
    color: I.Color = "black"


def _redact(g, p: VRedact, resolve, tmp):
    for r in p.regions:
        x, y = max(0, r.x), max(0, r.y)
        w, h = V.even(max(2, min(r.width, g.w - x))), V.even(max(2, min(r.height, g.h - y)))
        end = r.end if r.end is not None else 1e9
        en = f"between(t,{r.start},{end})"
        if p.style == "solid":
            g.vf(f"drawbox=x={x}:y={y}:w={w}:h={h}:color={ffmpeg_color(p.color)}:t=fill:enable='{en}'")
            continue
        a, b = _uid(g), _uid(g)
        s = max(0.2, p.strength)
        if p.style == "blur":
            fx = f"boxblur=luma_radius={max(2, int(min(w, h) / 6 * s))}:luma_power=3"
        else:
            blk = max(2, int(min(w, h) / 8 * s))
            fx = f"scale=max(2\\,iw/{blk}):max(2\\,ih/{blk}):flags=bilinear,scale={w}:{h}:flags=neighbor"
        _complex(g, lambda i, o, a=a, b=b, fx=fx, x=x, y=y, w=w, h=h, en=en:
                 f"[{i}]split[{a}][{b}];[{b}]crop={w}:{h}:{x}:{y},{fx}[{b}r];"
                 f"[{a}][{b}r]overlay={x}:{y}:enable='{en}'[{o}]")


def _drawtext_font() -> str:
    f = find_font(None, bold=True) or find_font(None)
    if not f:
        raise MediaError("No font found for drawtext; install a TTF font.")
    return V._esc_path(Path(f))


class VTimecode(I.Op):
    """Burn a running clock (HH:MM:SS.ms) or frame counter into the picture."""
    style: Literal["clock", "frames", "seconds"] = "clock"
    size: int = 36
    color: I.Color = "white"
    box: bool = True
    anchor: I.ANCHORS = "top_left"
    margin: int = 24
    offset: float = 0


def _timecode(g, p: VTimecode, resolve, tmp):
    if p.style == "clock":
        txt = f"%{{pts\\:hms\\:{p.offset}}}"
    elif p.style == "frames":
        txt = "%{frame_num}"
    else:
        txt = f"%{{eif\\:t+{p.offset}\\:d}}s"
    x, y = V.anchor_expr(p.anchor, p.margin)
    x, y = x.replace("W", "w").replace("-w-", "-text_w-").replace("(w-w)", "(w-text_w)"), \
        y.replace("H", "h").replace("-h-", "-text_h-").replace("(h-h)", "(h-text_h)")
    box = ":box=1:boxcolor=black@0.5:boxborderw=8" if p.box else ""
    g.vf(f"drawtext=fontfile='{_drawtext_font()}':text='{txt}':fontsize={p.size}:"
         f"fontcolor={ffmpeg_color(p.color)}:x={x}:y={y}{box}")


class VProgressBar(I.Op):
    """A bar that fills across the frame as the video plays (great for shorts / tutorials)."""
    height: int = 10
    color: I.Color = "#ff3d71"
    background: Optional[I.Color] = Field("#00000066", description="track colour, null for none")
    position: Literal["top", "bottom"] = "bottom"


def _progress(g, p: VProgressBar, resolve, tmp):
    h = max(2, p.height)
    y = 0 if p.position == "top" else g.h - h
    dur = max(0.01, g.duration)
    if p.background:
        g.vf(f"drawbox=x=0:y={y}:w=iw:h={h}:color={ffmpeg_color(p.background)}:t=fill")
    g.vf(f"drawbox=x=0:y={y}:w='max(1,iw*min(1,t/{dur:.3f}))':h={h}:color={ffmpeg_color(p.color)}:t=fill")


class VStabilize2(I.Op):
    """Reduce camera shake. method auto (best available: two-pass vidstab, else deshake), vidstab or deshake.
    smoothing (vidstab, frames 5-60): higher = smoother camera. zoom crops in % to hide moving edges.
    Put it first in the operations list for the best result."""
    method: Literal["auto", "vidstab", "deshake"] = "auto"
    smoothing: int = 15
    zoom: float = 5
    edge: Literal["blank", "original", "clamp", "mirror"] = "mirror"


def _stabilize(g, p: VStabilize2, resolve, tmp):
    can = ffmpeg_has_filter("vidstabdetect") and ffmpeg_has_filter("vidstabtransform")
    use_vs = (p.method == "vidstab" or p.method == "auto") and can and g.vlabel == "0:v" and not g.vchain
    if p.method == "vidstab" and not use_vs:
        raise MediaError("vidstab needs FFmpeg built with libvidstab and must be the first operation.")
    if not use_vs:
        g.vf(f"deshake=edge={p.edge}")
        return
    trf = tmp(".trf")
    run_ffmpeg(g.inputs[0] + ["-vf", f"vidstabdetect=shakiness=6:accuracy=12:result='{V._esc_path(trf)}'",
                              "-f", "null", "-"])
    g.vf(f"vidstabtransform=input='{V._esc_path(trf)}':smoothing={max(1, p.smoothing)}:zoom={p.zoom}:"
         f"optzoom=0:interpol=bicubic,unsharp=5:5:0.6:3:3:0.4")


for _n, _m, _f in [
    ("reframe", VReframe, _reframe), ("zoom", VZoom, _zoom), ("shake", VShake, _shake), ("mirror", VMirror, _mirror),
    ("letterbox", VLetterbox, _letterbox), ("hsl", VHSL, _hsl), ("split_tone", VSplitTone, _split_tone),
    ("white_balance", VWhiteBalance, _white_balance), ("posterize", VPosterize, _posterize), ("glow", VGlow, _glow),
    ("chromatic_aberration", VChromatic, _chromatic), ("glitch", VGlitch, _glitch), ("vhs", VVhs, _vhs),
    ("motion_blur", VMotionBlur, _motion_blur), ("trails", VTrails, _trails), ("edges", VEdges, _edges),
    ("redact", VRedact, _redact), ("timecode", VTimecode, _timecode), ("progress_bar", VProgressBar, _progress),
    ("stabilize", VStabilize2, _stabilize),
]:
    _register(_n, _m, _f)


# ---------------------------------------------------------------- whole-clip tools

def freeze_frame(src: Path, out: Path, time: float, duration: float) -> Path:
    info = probe(src)
    dur = float(info.get("duration") or 0)
    if not 0 <= time < dur:
        raise MediaError(f"time must be inside the clip (0 to {dur:.2f} s)")
    if duration <= 0:
        raise MediaError("duration must be > 0")
    fc = (f"[0:v]split[a][b];[a]trim=0:{time},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={duration}[va];"
          f"[b]trim=start={time},setpts=PTS-STARTPTS[vb];[va][vb]concat=n=2:v=1:a=0[vout]")
    args = ["-i", str(src)]
    audio = bool(info.get("has_audio"))
    maps = ["-map", "[vout]"]
    if audio:
        fc += (f";[0:a]asplit[x][y];[x]atrim=0:{time},asetpts=PTS-STARTPTS,apad=pad_dur={duration}[aa];"
               f"[y]atrim=start={time},asetpts=PTS-STARTPTS[ab];[aa][ab]concat=n=2:v=0:a=1[aout]")
        maps += ["-map", "[aout]"]
    run_ffmpeg(args + ["-filter_complex", fc] + maps + V.encode_args(out, audio=audio))
    return out


def loop(src: Path, out: Path, count: int = 2, duration: Optional[float] = None, boomerang: bool = False) -> Path:
    info = probe(src)
    d = float(info.get("duration") or 0)
    if d <= 0:
        raise MediaError("Could not read the clip duration")
    audio = bool(info.get("has_audio"))
    if boomerang:
        if d > 60:
            raise MediaError("boomerang loads the clip into memory; use a clip under 60 s")
        fc = "[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[bv]"
        if audio:
            fc += ";[0:a]asplit[x][y];[y]areverse[ry];[x][ry]concat=n=2:v=0:a=1[ba]"
        unit = 2 * d
        tmp_args = ["-i", str(src), "-filter_complex", fc, "-map", "[bv]"] + (["-map", "[ba]"] if audio else [])
        mid = out.with_name(out.stem + ".boomerang" + out.suffix)
        run_ffmpeg(tmp_args + V.encode_args(mid, audio=audio))
        try:
            return loop(mid, out, count=count, duration=duration, boomerang=False) if (count > 1 or duration) \
                else mid.replace(out)
        finally:
            if mid.exists():
                mid.unlink()
    n = max(1, count)
    if duration:
        n = max(1, math.ceil(duration / d))
    args = ["-stream_loop", str(n - 1), "-i", str(src)]
    if duration:
        args += ["-t", str(duration)]
    run_ffmpeg(args + V.encode_args(out, audio=audio))
    return out


class RampSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: float
    end: float
    speed: float = Field(..., gt=0.05, le=16)


def speed_ramp(src: Path, out: Path, segments: list[dict[str, Any]], keep_audio: bool = True) -> Path:
    info = probe(src)
    d = float(info.get("duration") or 0)
    segs = sorted((RampSegment(**s) for s in segments), key=lambda s: s.start)
    if not segs:
        raise MediaError("Give at least one segment {start, end, speed}")
    # fill gaps with normal speed so the whole clip is kept
    full: list[RampSegment] = []
    t = 0.0
    for s in segs:
        if s.start < t - 1e-6 or s.end <= s.start:
            raise MediaError("Segments must not overlap and need end > start")
        if s.start > t:
            full.append(RampSegment(start=t, end=s.start, speed=1))
        full.append(RampSegment(start=s.start, end=min(s.end, d), speed=s.speed))
        t = s.end
    if t < d - 0.02:
        full.append(RampSegment(start=t, end=d, speed=1))
    audio = bool(info.get("has_audio")) and keep_audio
    n = len(full)
    parts = [f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, s in enumerate(full):
        parts.append(f"[s{i}]trim={s.start}:{s.end},setpts=(PTS-STARTPTS)/{s.speed}[v{i}]")
    if audio:
        parts.append("[0:a]asplit=" + str(n) + "".join(f"[t{i}]" for i in range(n)))
        for i, s in enumerate(full):
            parts.append(f"[t{i}]atrim={s.start}:{s.end},asetpts=PTS-STARTPTS,{V.atempo_chain(s.speed)}[a{i}]")
        parts.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vout][aout]")
    else:
        parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vout]")
    args = ["-i", str(src), "-filter_complex", ";".join(parts), "-map", "[vout]"] + (["-map", "[aout]"] if audio else [])
    run_ffmpeg(args + V.encode_args(out, audio=audio))
    return out


def best_thumbnails(src: Path, out_dir: Path, stem: str, count: int = 3, width: int = 1280) -> list[Path]:
    """Pick representative, sharp frames (ffmpeg 'thumbnail' filter over evenly spaced windows)."""
    info = probe(src)
    d = float(info.get("duration") or 0)
    fps = float(info.get("fps") or 30)
    n = max(1, min(12, count))
    outs = []
    for i in range(n):
        t0 = d * i / n
        win = max(1, int(min(d / n, 10) * fps * 0.9))
        o = out_dir / f"{stem}_thumb{i + 1}.jpg"
        k = 2
        while o.exists():
            o = out_dir / f"{stem}_thumb{i + 1}-{k}.jpg"
            k += 1
        run_ffmpeg(["-ss", f"{t0:.3f}", "-i", str(src), "-vf", f"thumbnail={win},scale={V.even(width)}:-2",
                    "-frames:v", "1", "-q:v", "2", str(o)])
        outs.append(o)
    return outs
