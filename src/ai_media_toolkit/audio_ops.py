"""Audio operations (FFmpeg)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import ValidationError

from . import image_ops as I
from .core import MediaError, ffmpeg_capture, probe, run_ffmpeg, explain_params
from .video_ops import atempo_chain


def audio_codec_args(out: Path) -> list[str]:
    ext = out.suffix.lower()
    table = {".wav": ["-c:a", "pcm_s16le"], ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
             ".m4a": ["-c:a", "aac", "-b:a", "192k"], ".aac": ["-c:a", "aac", "-b:a", "192k"],
             ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libvorbis", "-q:a", "6"], ".opus": ["-c:a", "libopus", "-b:a", "128k"]}
    if ext not in table:
        raise MediaError(f"Unsupported audio output {ext}. Use .wav, .mp3, .m4a, .flac, .ogg or .opus")
    return table[ext]


class Volume(I.Op):
    """Change loudness by db (+/-) or factor."""
    db: Optional[float] = None
    factor: Optional[float] = None


class Normalize(I.Op):
    """Loudness-normalise (EBU R128). -14 LUFS streaming, -16 podcast, -23 broadcast."""
    target_lufs: float = -14
    true_peak: float = -1


class Fade(I.Op):
    """Fade in at the start and/or out at the end (seconds)."""
    fade_in: float = 0
    fade_out: float = 0


class Tempo(I.Op):
    """Speed up / slow down WITHOUT changing pitch (0.5-4)."""
    factor: float = 1.0


class Pitch(I.Op):
    """Shift pitch by semitones WITHOUT changing speed (e.g. +12 = one octave up, -3 = deeper voice)."""
    semitones: float = 0


class EQ(I.Op):
    """Tone controls in dB: bass (~100 Hz), mid (~1 kHz), treble (~8 kHz). Plus optional highpass/lowpass Hz."""
    bass: float = 0
    mid: float = 0
    treble: float = 0
    highpass: Optional[float] = None
    lowpass: Optional[float] = None


class Denoise(I.Op):
    """Reduce steady background noise (hiss, hum). strength 1-40 (dB of reduction)."""
    strength: float = 12


class Echo(I.Op):
    """Echo / simple reverb. delay ms, decay 0-1. preset 'room' or 'hall' sets both."""
    delay_ms: float = 120
    decay: float = 0.35
    preset: Optional[Literal["room", "hall", "canyon"]] = None


class Compress(I.Op):
    """Dynamic range compression to even out levels (voice-over polish). threshold dB, ratio."""
    threshold_db: float = -18
    ratio: float = 3
    makeup_db: float = 3


class TrimSilence(I.Op):
    """Remove silence from the start and end (and optionally all long pauses)."""
    threshold_db: float = -45
    min_silence: float = 0.4
    remove_pauses: bool = False


class Reverse(I.Op):
    """Play backwards."""


class Channels(I.Op):
    """Convert to mono or stereo."""
    layout: Literal["mono", "stereo"] = "stereo"


class SampleRate(I.Op):
    """Resample to a new rate (Hz)."""
    rate: int = 48000


class Lofi(I.Op):
    """Telephone / radio / lo-fi character."""
    style: Literal["telephone", "radio", "lofi"] = "radio"


AUDIO_OPS: dict[str, type[I.Op]] = {
    "volume": Volume, "normalize": Normalize, "fade": Fade, "tempo": Tempo, "pitch": Pitch, "eq": EQ,
    "denoise": Denoise, "echo": Echo, "compress": Compress, "trim_silence": TrimSilence, "reverse": Reverse,
    "channels": Channels, "sample_rate": SampleRate, "lofi": Lofi,
}


EXTRA_HANDLERS: dict[type, Callable[..., list[str]]] = {}  # filled by audio_extra


def audio_filters(ops: list[dict[str, Any]], duration: float, sample_rate: int) -> list[str]:
    fs: list[str] = []
    for op in ops:
        if not isinstance(op, dict) or "op" not in op:
            raise MediaError(f"Each operation needs an 'op' key, got {op!r}")
        model = AUDIO_OPS.get(op["op"])
        if not model:
            raise MediaError(_unknown_audio(op['op']))
        try:
            p = model(**{k: v for k, v in op.items() if k != "op"})
        except ValidationError as e:
            raise MediaError(explain_params("audio", op["op"], e, list(model.model_fields))) from None
        handler = EXTRA_HANDLERS.get(type(p))
        if handler:
            fs += handler(p, duration, sample_rate)
            if isinstance(p, _speed_model()):
                duration /= p.factor
            continue
        if isinstance(p, Volume):
            fs.append(f"volume={p.db}dB" if p.db is not None else f"volume={p.factor if p.factor is not None else 1}")
        elif isinstance(p, Normalize):
            fs.append(f"loudnorm=I={p.target_lufs}:TP={p.true_peak}:LRA=11")
        elif isinstance(p, Fade):
            if p.fade_in:
                fs.append(f"afade=t=in:st=0:d={p.fade_in}")
            if p.fade_out:
                fs.append(f"afade=t=out:st={max(0, duration - p.fade_out):.3f}:d={p.fade_out}")
        elif isinstance(p, Tempo):
            fs.append(atempo_chain(p.factor))
            duration /= p.factor
        elif isinstance(p, Pitch):
            ratio = 2 ** (p.semitones / 12)
            fs.append(f"asetrate={int(sample_rate * ratio)},aresample={sample_rate},{atempo_chain(1 / ratio)}")
        elif isinstance(p, EQ):
            if p.highpass:
                fs.append(f"highpass=f={p.highpass}")
            if p.lowpass:
                fs.append(f"lowpass=f={p.lowpass}")
            if p.bass:
                fs.append(f"bass=g={p.bass}:f=100")
            if p.mid:
                fs.append(f"equalizer=f=1000:t=q:w=1:g={p.mid}")
            if p.treble:
                fs.append(f"treble=g={p.treble}:f=8000")
        elif isinstance(p, Denoise):
            fs.append(f"afftdn=nr={max(1, min(97, p.strength))}:nf=-40")
        elif isinstance(p, Echo):
            d, dec = p.delay_ms, p.decay
            if p.preset == "room":
                fs.append("aecho=0.8:0.85:40|70:0.3|0.2")
            elif p.preset == "hall":
                fs.append("aecho=0.8:0.9:120|240|360:0.35|0.25|0.15")
            elif p.preset == "canyon":
                fs.append("aecho=0.8:0.88:500|1000:0.4|0.25")
            else:
                fs.append(f"aecho=0.8:0.88:{d}:{dec}")
        elif isinstance(p, Compress):
            fs.append(f"acompressor=threshold={10 ** (p.threshold_db / 20):.5f}:ratio={p.ratio}:attack=10:release=200:makeup={10 ** (p.makeup_db / 20):.3f}")
        elif isinstance(p, TrimSilence):
            base = f"silenceremove=start_periods=1:start_threshold={p.threshold_db}dB:start_silence=0.05"
            if p.remove_pauses:
                fs.append(base + f":stop_periods=-1:stop_threshold={p.threshold_db}dB:stop_duration={p.min_silence}")
            else:
                fs.append(base)
                fs.append(f"areverse,silenceremove=start_periods=1:start_threshold={p.threshold_db}dB:start_silence=0.05,areverse")
        elif isinstance(p, Reverse):
            fs.append("areverse")
        elif isinstance(p, Channels):
            fs.append(f"aformat=channel_layouts={p.layout}")
        elif isinstance(p, SampleRate):
            fs.append(f"aresample={p.rate}")
            sample_rate = p.rate
        elif isinstance(p, Lofi):
            fs.append({"telephone": "highpass=f=400,lowpass=f=3200,acompressor=ratio=4",
                       "radio": "highpass=f=200,lowpass=f=5000,acompressor=ratio=3",
                       "lofi": "lowpass=f=3500,aresample=22050,aresample=44100,volume=0.9"}[p.style])
    return fs


def edit_audio(src: Path, out: Path, ops: list[dict[str, Any]], *, start: Optional[float] = None,
               end: Optional[float] = None) -> Path:
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no audio.")
    dur = float(info.get("duration") or 0)
    pre = (["-ss", str(start)] if start else []) + ["-i", str(src)]
    if end is not None:
        pre += ["-t", str(max(0.01, end - (start or 0)))]
        dur = end - (start or 0)
    elif start:
        dur -= start
    fs = audio_filters(ops, dur, int(info.get("sample_rate") or 48000))
    args = pre + ["-vn"] + (["-af", ",".join(fs)] if fs else [])
    run_ffmpeg(args + audio_codec_args(out) + [str(out)])
    return out


def mix(tracks: list[dict[str, Any]], out: Path, resolve, *, duration: Optional[float] = None) -> Path:
    """tracks: [{path, start (s, where it begins in the mix), volume, trim_start, duration, fade_in, fade_out, loop}]"""
    if not tracks:
        raise MediaError("mix needs at least one track")
    args: list[str] = []
    parts = []
    ends = []
    for k, t in enumerate(tracks):
        src = resolve(t["path"])
        info = probe(src)
        if not info.get("has_audio"):
            raise MediaError(f"{src.name} has no audio")
        if t.get("loop"):
            args += ["-stream_loop", "-1"]
        if t.get("trim_start"):
            args += ["-ss", str(t["trim_start"])]
        args += ["-i", str(src)]
        f = ["aresample=48000", "aformat=channel_layouts=stereo:sample_fmts=fltp"]
        d = t.get("duration") or (None if t.get("loop") else float(info.get("duration") or 0) - float(t.get("trim_start") or 0))
        if d:
            f.append(f"atrim=0:{d}")
        if t.get("fade_in"):
            f.append(f"afade=t=in:st=0:d={t['fade_in']}")
        if t.get("fade_out") and d:
            f.append(f"afade=t=out:st={max(0, d - t['fade_out'])}:d={t['fade_out']}")
        f.append(f"volume={t.get('volume', 1.0)}")
        st = float(t.get("start") or 0)
        if st:
            f.append(f"adelay={int(st * 1000)}:all=1")
        parts.append(f"[{k}:a]{','.join(f)}[t{k}]")
        if d:
            ends.append(st + d)
    total = duration or (max(ends) if ends else None)
    labels = "".join(f"[t{k}]" for k in range(len(tracks)))
    mixf = f"{labels}amix=inputs={len(tracks)}:duration=longest:normalize=0"
    if total:
        mixf += f",atrim=0:{total}"
    parts.append(mixf + ",alimiter=limit=0.97[aout]")
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "[aout]"] + audio_codec_args(out) + [str(out)])
    return out


def concat(srcs: list[Path], out: Path, crossfade: float = 0.0) -> Path:
    args: list[str] = []
    for s in srcs:
        args += ["-i", str(s)]
    parts = [f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo:sample_fmts=fltp[a{k}]" for k in range(len(srcs))]
    if crossfade > 0 and len(srcs) > 1:
        cur = "a0"
        for k in range(1, len(srcs)):
            parts.append(f"[{cur}][a{k}]acrossfade=d={crossfade}[x{k}]")
            cur = f"x{k}"
        parts.append(f"[{cur}]anull[aout]")
    else:
        parts.append("".join(f"[a{k}]" for k in range(len(srcs))) + f"concat=n={len(srcs)}:v=0:a=1[aout]")
    run_ffmpeg(args + ["-filter_complex", ";".join(parts), "-map", "[aout]"] + audio_codec_args(out) + [str(out)])
    return out


def generate(out: Path, kind: str = "tone", duration: float = 3.0, frequency: float = 440.0, volume: float = 0.5) -> Path:
    src = {
        "tone": f"sine=frequency={frequency}:sample_rate=48000:duration={duration}",
        "silence": f"anullsrc=r=48000:cl=stereo,atrim=0:{duration}",
        "white_noise": f"anoisesrc=d={duration}:c=white:r=48000:a={volume}",
        "pink_noise": f"anoisesrc=d={duration}:c=pink:r=48000:a={volume}",
        "brown_noise": f"anoisesrc=d={duration}:c=brown:r=48000:a={volume}",
    }.get(kind)
    if not src:
        raise MediaError("kind must be tone, silence, white_noise, pink_noise or brown_noise")
    af = f"volume={volume}" if kind == "tone" else "anull"
    run_ffmpeg(["-f", "lavfi", "-i", src, "-af", af + ",aformat=channel_layouts=stereo"] + audio_codec_args(out) + [str(out)])
    return out


def analyze(src: Path, silence_db: float = -40, min_silence: float = 0.5) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_audio"):
        raise MediaError(f"{src.name} has no audio")
    log = ffmpeg_capture(["-i", str(src), "-vn", "-af",
                          f"ebur128=peak=true,silencedetect=n={silence_db}dB:d={min_silence},volumedetect", "-f", "null", "-"])

    def grab(pat: str) -> Optional[float]:
        m = re.findall(pat, log)
        return float(m[-1]) if m else None

    starts = [float(x) for x in re.findall(r"silence_start: (-?[0-9.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", log)]
    silences = [{"start": round(max(0, s), 3), "end": round(e, 3)} for s, e in zip(starts, ends)]
    if len(starts) > len(ends):
        silences.append({"start": round(starts[-1], 3), "end": info.get("duration")})
    return {
        "duration": info.get("duration"), "sample_rate": info.get("sample_rate"), "channels": info.get("channels"),
        "integrated_lufs": grab(r"I:\s+(-?[0-9.]+) LUFS"),
        "loudness_range_lu": grab(r"LRA:\s+(-?[0-9.]+) LU"),
        "true_peak_dbfs": grab(r"Peak:\s+(-?[0-9.]+) dBFS"),
        "mean_volume_db": grab(r"mean_volume: (-?[0-9.]+) dB"),
        "max_volume_db": grab(r"max_volume: (-?[0-9.]+) dB"),
        "silences": silences[:200],
    }


def waveform(src: Path, out: Path, width: int = 1600, height: int = 300, color: str = "#4fc3f7") -> Path:
    run_ffmpeg(["-i", str(src), "-filter_complex",
                f"aformat=channel_layouts=mono,showwavespic=s={width}x{height}:colors={color.replace('#', '0x')}",
                "-frames:v", "1", str(out)])
    return out


def beats(src: Path, sensitivity: float = 1.5) -> list[float]:
    """Rough onset/beat detection from short-term energy peaks; useful for cutting video on the beat."""
    import subprocess

    import numpy as np

    from .core import find_tools

    exe = find_tools().ffmpeg
    raw = subprocess.run([exe, "-v", "error", "-i", str(src), "-ac", "1", "-ar", "11025", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    if x.size == 0:
        return []
    hop = 256
    n = x.size // hop
    e = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1))
    flux = np.maximum(0, np.diff(e, prepend=e[0]))
    win = 43
    out, last = [], -1.0
    for i in range(n):
        lo, hi = max(0, i - win), min(n, i + win)
        local = flux[lo:hi]
        near = flux[max(0, i - 4):min(n, i + 5)]
        if flux[i] > 0 and flux[i] > local.mean() + sensitivity * local.std() and flux[i] == near.max():
            t = i * hop / 11025
            if t - last > 0.2:
                out.append(round(t, 3))
                last = t
    return out


def db_to_factor(db: float) -> float:
    return math.pow(10, db / 20)


def _speed_model():
    from .audio_extra import Speed
    return Speed


from . import audio_extra  # noqa: E402,F401  (registers more ops)


def _unknown_audio(name):
    from .core import unknown_op_message
    from . import audio_ops as _A, image_ops as _I, video_ops as _V

    others = {"image": list(_I.IMAGE_OPS), "video": list(_V.VIDEO_OPS), "audio": list(_A.AUDIO_OPS)}
    others.pop("audio")
    return unknown_op_message("audio", name, list(AUDIO_OPS), others)
