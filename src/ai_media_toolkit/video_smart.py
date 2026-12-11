"""Higher-level video helpers: silence jump cuts, cutting sections out, beat-synced montages and audiograms."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageFilter, ImageOps

from . import audio_ops as A
from . import image_ops as I
from . import video_ops as V
from .core import MediaError, ffmpeg_color, parse_color, probe, run_ffmpeg


def keep_segments_from_removals(duration: float, remove: list[list[float]]) -> list[tuple[float, float]]:
    spans = []
    for r in remove:
        if len(r) != 2:
            raise MediaError("Each section to remove must be [start, end] in seconds")
        a, b = float(r[0]), float(r[1])
        if b <= a:
            raise MediaError(f"Section [{a}, {b}] ends before it starts")
        spans.append((max(0.0, a), min(duration, b)))
    spans.sort()
    keep, t = [], 0.0
    for a, b in spans:
        if a > t:
            keep.append((t, a))
        t = max(t, b)
    if duration - t > 0.01:
        keep.append((t, duration))
    if not keep:
        raise MediaError("That would remove the whole video")
    return keep


def keep_only(src: Path, out: Path, keep: list[tuple[float, float]], crf: int = 18) -> Path:
    """Render only the given [start, end] spans of a video, joined together (frame-accurate)."""
    info = probe(src)
    expr = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in keep)
    if not info.get("width"):  # sound only
        if not info.get("has_audio"):
            raise MediaError(f"{src.name} has no video or audio to cut.")
        run_ffmpeg(["-i", str(src), "-af", f"aselect='{expr}',asetpts=N/SR/TB", "-vn", str(out)])
        return out
    vf = f"select='{expr}',setpts=N/FRAME_RATE/TB"
    args = ["-i", str(src), "-vf", vf]
    has_audio = bool(info.get("has_audio"))
    if has_audio:
        args += ["-af", f"aselect='{expr}',asetpts=N/SR/TB"]
    run_ffmpeg(args + V.encode_args(out, crf=crf, audio=has_audio))
    return out


def jump_cut(src: Path, out: Path, *, silence_db: float = -35, min_silence: float = 0.4, padding: float = 0.12,
             crf: int = 18) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no audio track, so there are no pauses to find")
    dur = float(info.get("duration") or 0)
    sil = A.analyze(src, silence_db=silence_db, min_silence=min_silence).get("silences") or []
    remove = []
    for s in sil:
        a = float(s["start"]) + padding
        b = float(s.get("end") or dur) - padding
        if b - a > 0.05:
            remove.append([a, b])
    if not remove:
        raise MediaError("No pauses found. Try a higher silence_db (e.g. -30) or a shorter min_silence.")
    keep = keep_segments_from_removals(dur, remove)
    keep_only(src, out, keep, crf=crf)
    new = float(probe(out).get("duration") or 0)
    return {"pauses_removed": len(remove), "original_duration": round(dur, 2), "new_duration": round(new, 2),
            "seconds_saved": round(dur - new, 2), "kept_sections": [[round(a, 2), round(b, 2)] for a, b in keep][:200]}


def beat_grid(music: Path, sensitivity: float = 1.5) -> tuple[list[float], Optional[float]]:
    beats = A.beats(music, sensitivity)
    dur = float(probe(music).get("duration") or 0)
    if len(beats) >= 8:
        gaps = [b - a for a, b in zip(beats, beats[1:]) if 0.25 < b - a < 2.0]
        if len(gaps) >= 4:
            period = statistics.median(gaps)
            first = beats[0]
            first -= period * int((first + 0.05) / period)  # extend the grid back towards 0
            grid = [first + k * period for k in range(int((dur - first) / period) + 1)]
            return [round(g, 3) for g in grid], round(60 / period, 1)
    return [round(t, 3) for t in beats], None


def montage_timeline(clips: list[Path], music: Path, *, beats_per_cut: int = 2, duration: Optional[float] = None,
                     width: int = 1920, height: int = 1080, fps: float = 30, sensitivity: float = 1.5,
                     transition: str = "none", music_volume: float = 1.0, keep_clip_audio: bool = False,
                     fallback_cut: float = 1.0) -> tuple[dict[str, Any], dict[str, Any]]:
    if not clips:
        raise MediaError("No clips given")
    mdur = float(probe(music).get("duration") or 0)
    total = min(duration or mdur, mdur) if mdur else (duration or 15)
    grid, bpm = beat_grid(music, sensitivity)
    cuts = [0.0] + [g for g in grid[beats_per_cut::beats_per_cut] if g < total - 0.2]
    if len(cuts) < 2:
        cuts = [k * fallback_cut for k in range(int(total / fallback_cut))]
    cuts.append(total)
    durs = [b - a for a, b in zip(cuts, cuts[1:]) if b - a > 0.1]
    infos = [probe(c) for c in clips]
    offsets = [0.0] * len(clips)
    tl_clips = []
    for k, d in enumerate(durs):
        i = k % len(clips)
        c, inf = clips[i], infos[i]
        if inf.get("kind") == "image":
            tl_clips.append({"path": str(c), "duration": d, "transition": transition, "transition_duration": 0.3})
            continue
        cd = float(inf.get("duration") or 0)
        if cd <= 0.2:
            raise MediaError(f"{c.name} looks empty")
        start = offsets[i] if offsets[i] + d <= cd else 0.0
        seg = min(d, cd)
        tl_clips.append({"path": str(c), "start": round(start, 3), "end": round(start + seg, 3), "transition": transition,
                         "transition_duration": 0.3})
        offsets[i] = start + seg + 0.5 if start + seg + 0.5 < cd else 0.0
    spec = {"width": width, "height": height, "fps": fps, "clips": tl_clips, "keep_clip_audio": keep_clip_audio,
            "audio": [{"path": str(music), "volume": music_volume, "duration": total, "fade_out": min(2.0, total / 4)}],
            "fade_out": 0.4}
    return spec, {"cuts": len(tl_clips), "estimated_bpm": bpm, "duration": round(total, 2)}


def _background(w: int, h: int, background: Any, image: Optional[Path]) -> Image.Image:
    if image is not None:
        im = I.load_image(image).convert("RGB")
        bg = ImageOps.fit(im, (w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(max(w, h) / 40))
        return Image.blend(bg, Image.new("RGB", (w, h), (0, 0, 0)), 0.45).convert("RGBA")
    if isinstance(background, list) and background and not isinstance(background[0], (int, float)):
        return I.gradient_image(w, h, background, "vertical").convert("RGBA")
    return Image.new("RGBA", (w, h), parse_color(background or "#101018"))


def audiogram(audio: Path, out: Path, tmp: Callable[[str], Path], *, image: Optional[Path] = None,
              title: Optional[str] = None, subtitle: Optional[str] = None, style: str = "wave",
              width: int = 1080, height: int = 1080, color: Any = "#4fc3f7", background: Any = None,
              font: Optional[str] = None, fps: int = 30, crf: int = 20) -> Path:
    """Podcast/music clip video: background, optional cover image and title, and a live audio visualiser."""
    if style not in ("wave", "bars", "line", "spectrum"):
        raise MediaError("style must be wave, bars, line or spectrum")
    if not probe(audio).get("has_audio"):
        raise MediaError(f"{audio.name} has no audio")
    W, H = V.even(width), V.even(height)
    canvas = _background(W, H, background, image)
    s = min(W, H) / 1080
    y_text = H * 0.62
    if image is not None:
        cover = I.load_image(image).convert("RGBA")
        side = int(min(W, H) * 0.42)
        cover = ImageOps.fit(cover, (side, side), Image.LANCZOS)
        mask = Image.new("L", cover.size, 0)
        from PIL import ImageDraw

        ImageDraw.Draw(mask).rounded_rectangle((0, 0, side - 1, side - 1), int(side * 0.06), fill=255)
        cover.putalpha(mask)
        canvas.alpha_composite(cover, (W // 2 - side // 2, int(H * 0.36) - side // 2))
    else:
        y_text = H * 0.40
    if title:
        t = I.render_text_image(I.Text(text=title, size=int(64 * s), bold=True, font=font, color="white",
                                       max_width=int(W * 0.86)))
        canvas.alpha_composite(t, (W // 2 - t.width // 2, int(y_text - t.height / 2)))
        y_text += t.height * 0.55 + 30 * s
    if subtitle:
        t = I.render_text_image(I.Text(text=subtitle, size=int(38 * s), font=font, color=[255, 255, 255, 190],
                                       max_width=int(W * 0.86)))
        canvas.alpha_composite(t, (W // 2 - t.width // 2, int(y_text)))
    bg_png = tmp(".png")
    canvas.convert("RGB").save(bg_png)
    vw, vh = V.even(W * 0.84), V.even(H * 0.16)
    col = ffmpeg_color(color)
    if style == "wave":
        viz = f"showwaves=s={vw}x{vh}:mode=cline:rate={fps}:colors={col}:scale=sqrt"
    elif style == "line":
        viz = f"showwaves=s={vw}x{vh}:mode=line:rate={fps}:colors={col}:draw=full"
    elif style == "bars":
        viz = None  # drawn in Python: rounded, mirrored frequency bars
    else:
        viz = f"showspectrum=s={vw}x{vh}:slide=scroll:mode=combined:color=intensity:scale=cbrt,fps={fps},format=rgba," \
              f"colorchannelmixer=aa=0.9"
    y = int(H * 0.86 - vh / 2) if image is not None or title else int(H / 2 - vh / 2)
    # two passes: render the visualiser on its own (with alpha), then lay it over the still background.
    # Doing both in one graph makes ffmpeg buffer the looped still without limit for some visualisers.
    viz_mov = tmp(".mov")
    if viz is None:
        _bars_video(audio, viz_mov, vw, vh, fps, parse_color(color))
    else:
        run_ffmpeg(["-i", str(audio), "-filter_complex", f"[0:a]aformat=channel_layouts=mono,{viz},format=rgba[viz]",
                    "-map", "[viz]", "-c:v", "qtrle", str(viz_mov)])
    fc = f"[0:v][1:v]overlay=x=(W-w)/2:y={y}:shortest=1,format=yuv420p[v]"
    run_ffmpeg(["-loop", "1", "-framerate", str(fps), "-i", str(bg_png), "-i", str(viz_mov), "-i", str(audio),
                "-filter_complex", fc, "-map", "[v]", "-map", "2:a", "-shortest"] + V.encode_args(out, crf=crf, audio=True))
    return out


def _bars_video(audio: Path, out: Path, w: int, h: int, fps: int, color: tuple[int, int, int, int], bars: int = 48) -> None:
    import subprocess

    import numpy as np
    from PIL import ImageDraw

    from .core import find_tools

    exe = find_tools().ffmpeg
    sr = 22050
    x = np.frombuffer(subprocess.run([exe, "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                                     capture_output=True).stdout, np.float32)
    if x.size == 0:
        raise MediaError("Could not read the audio")
    n_frames = max(1, int(len(x) / sr * fps))
    win = 2048
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    edges = np.geomspace(50, 9000, bars + 1)
    idx = [(np.searchsorted(freqs, a), max(np.searchsorted(freqs, a) + 1, np.searchsorted(freqs, b))) for a, b in zip(edges, edges[1:])]
    pad = np.concatenate([np.zeros(win // 2, np.float32), x, np.zeros(win, np.float32)])
    mags = np.empty((n_frames, bars), np.float32)
    for f in range(n_frames):
        c = int(f * sr / fps)
        spec = np.abs(np.fft.rfft(pad[c:c + win] * hann))
        mags[f] = [spec[a:b].mean() for a, b in idx]
    db = 20 * np.log10(mags + 1e-6)
    top = np.percentile(db, 99.5)
    lvl = np.clip((db - (top - 50)) / 50, 0, 1) ** 1.4
    cmd = [exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "qtrle", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    slot = w / bars
    bw = max(2.0, slot * 0.62)
    smooth = np.zeros(bars, np.float32)
    try:
        for f in range(n_frames):
            smooth = np.maximum(lvl[f], smooth * 0.82)  # fast rise, gentle fall
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            for k, v in enumerate(smooth):
                bh = max(bw, v * h * 0.96)
                cx = slot * (k + 0.5)
                d.rounded_rectangle((cx - bw / 2, h / 2 - bh / 2, cx + bw / 2, h / 2 + bh / 2), bw / 2, fill=color)
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise MediaError("Rendering the visualiser failed")
