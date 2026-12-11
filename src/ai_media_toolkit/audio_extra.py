"""More audio effects (registered into audio_ops.AUDIO_OPS) and audio tools: reverb, modulation
effects, distortion, dynamics, stereo tools, repair (declick, declip, dehum), voice presets,
vocal removal; split on silence, loop to length, cut sections, spectrogram."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import Field

from . import audio_ops as A
from . import image_ops as I
from .core import MediaError, probe, run_ffmpeg

Handler = Callable[[Any, float, int], list[str]]


def _reg(name: str, model: type[I.Op], fn: Handler) -> None:
    A.AUDIO_OPS[name] = model
    A.EXTRA_HANDLERS[model] = fn


class Reverb(I.Op):
    """Room sound. preset: small_room, room, hall, cathedral, plate. mix 0-1 (wet amount)."""
    preset: Literal["small_room", "room", "hall", "cathedral", "plate"] = "room"
    mix: float = 0.35


_REVERB = {"small_room": (0.18, 8, 0.55), "room": (0.35, 10, 0.6), "hall": (0.9, 14, 0.68),
           "cathedral": (2.2, 18, 0.74), "plate": (0.6, 16, 0.7)}


def _reverb(p: Reverb, dur, sr):
    length, taps, decay = _REVERB[p.preset]
    m = max(0.0, min(1.0, p.mix))
    delays, decays = [], []
    for k in range(taps):
        t = length * 1000 * ((k + 1) / taps) ** 1.3 + 7 * (k % 3)
        delays.append(f"{t:.0f}")
        decays.append(f"{(decay ** (k + 1)) * m:.3f}")
    tone = "lowpass=f=6000," if p.preset != "plate" else "highpass=f=200,"
    return [f"aecho=1:{0.6 + 0.3 * m:.2f}:{'|'.join(delays)}:{'|'.join(decays)}", tone.rstrip(",")]


class Chorus(I.Op):
    """Thicken a sound with slightly detuned copies. depth 0-1."""
    depth: float = 0.5


def _chorus(p: Chorus, dur, sr):
    d = max(0.05, min(1.0, p.depth))
    return [f"chorus=0.6:0.9:50|60|40:{0.4 * d:.2f}|{0.32 * d:.2f}|{0.3 * d:.2f}:0.25|0.4|0.3:{2 * d:.2f}|{2.3 * d:.2f}|{1.3 * d:.2f}"]


class Flanger(I.Op):
    """Jet-plane sweep. speed Hz (0.1-10), depth ms (0-10)."""
    speed: float = 0.5
    depth: float = 2


def _flanger(p: Flanger, dur, sr):
    return [f"flanger=delay=0:depth={max(0, min(10, p.depth))}:speed={max(0.1, min(10, p.speed))}:regen=20:width=70"]


class Phaser(I.Op):
    """Swirling phase sweep. speed Hz."""
    speed: float = 0.5


def _phaser(p: Phaser, dur, sr):
    return [f"aphaser=in_gain=0.4:out_gain=0.74:delay=3:decay=0.4:speed={max(0.1, min(2, p.speed))}:type=t"]


class Tremolo(I.Op):
    """Volume wobble. speed Hz, depth 0-1."""
    speed: float = 5
    depth: float = 0.5


def _tremolo(p: Tremolo, dur, sr):
    return [f"tremolo=f={max(0.1, min(20000, p.speed))}:d={max(0.0, min(1.0, p.depth))}"]


class Vibrato(I.Op):
    """Pitch wobble. speed Hz, depth 0-1."""
    speed: float = 5
    depth: float = 0.5


def _vibrato(p: Vibrato, dur, sr):
    return [f"vibrato=f={max(0.1, min(20000, p.speed))}:d={max(0.0, min(1.0, p.depth))}"]


class Distortion(I.Op):
    """Overdrive / fuzz. amount 0-1. style soft (warm), hard (aggressive), bitcrush (8-bit)."""
    amount: float = 0.5
    style: Literal["soft", "hard", "bitcrush"] = "soft"


def _distortion(p: Distortion, dur, sr):
    a = max(0.0, min(1.0, p.amount))
    if p.style == "bitcrush":
        return [f"acrusher=bits={max(2, int(12 - 9 * a))}:mode=log:aa=1:samples={1 + int(6 * a)}"]
    pre = f"volume={1 + 9 * a:.2f}"
    clip = "tanh" if p.style == "soft" else "hard"
    return [pre, f"asoftclip=type={clip}", f"volume={1 / (1 + 3 * a):.3f}"]


class Gate(I.Op):
    """Noise gate: silence everything quieter than threshold_db (removes hiss between words)."""
    threshold_db: float = -45
    release_ms: float = 150


def _gate(p: Gate, dur, sr):
    return [f"agate=threshold={10 ** (p.threshold_db / 20):.6f}:ratio=10:attack=5:release={max(1, p.release_ms)}"]


class Limiter(I.Op):
    """Brick-wall limiter so nothing peaks above ceiling_db (e.g. -1)."""
    ceiling_db: float = -1


def _limiter(p: Limiter, dur, sr):
    return [f"alimiter=limit={10 ** (min(0, p.ceiling_db) / 20):.4f}:level=disabled"]


class DeEsser(I.Op):
    """Tame harsh 's' sounds in speech. intensity 0-1."""
    intensity: float = 0.5


def _deesser(p: DeEsser, dur, sr):
    return [f"deesser=i={max(0.0, min(1.0, p.intensity))}:m=0.5:f=0.5:s=o"]


class StereoWiden(I.Op):
    """Make stereo wider (amount 1-3) or narrower (0-1)."""
    amount: float = 1.8


def _widen(p: StereoWiden, dur, sr):
    return ["aformat=channel_layouts=stereo", f"extrastereo=m={max(0.0, min(4.0, p.amount))}"]


class Pan(I.Op):
    """Place the sound left (-1) to right (1)."""
    position: float = 0


def _pan(p: Pan, dur, sr):
    x = max(-1.0, min(1.0, p.position))
    lg, rg = math.cos((x + 1) * math.pi / 4), math.sin((x + 1) * math.pi / 4)
    return ["aformat=channel_layouts=stereo", f"pan=stereo|c0={lg:.3f}*c0+{lg:.3f}*c1|c1={rg:.3f}*c0+{rg:.3f}*c1"]


class AutoPan(I.Op):
    """Sound circles between the speakers ('8D audio' at speed ~0.1 Hz with reverb)."""
    speed: float = 0.15
    depth: float = 1.0


def _autopan(p: AutoPan, dur, sr):
    return ["aformat=channel_layouts=stereo",
            f"apulsator=mode=sine:hz={max(0.01, min(100, p.speed))}:amount={max(0.0, min(1.0, p.depth))}"]


class VoiceEnhance(I.Op):
    """One-click podcast / voice-over polish: rumble cut, de-ess, compression, presence boost, loudness
    to target_lufs (-16 podcasts, -14 YouTube)."""
    target_lufs: float = -16
    denoise: bool = True


def _voice(p: VoiceEnhance, dur, sr):
    fs = ["highpass=f=80"]
    if p.denoise:
        fs.append("afftdn=nr=12:nf=-45")
    fs += ["deesser=i=0.4", "acompressor=threshold=0.08:ratio=3:attack=8:release=150:makeup=2",
           "equalizer=f=3500:t=q:w=1.2:g=3", "equalizer=f=250:t=q:w=1:g=-2",
           f"loudnorm=I={p.target_lufs}:TP=-1.5:LRA=9"]
    return fs


class Character(I.Op):
    """Voice / sound character: robot, underwater, megaphone, walkie_talkie, cave, chipmunk, monster."""
    style: Literal["robot", "underwater", "megaphone", "walkie_talkie", "cave", "chipmunk", "monster"]


def _character(p: Character, dur, sr):
    s = p.style
    if s == "robot":
        return ["afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
                "aecho=0.8:0.8:6:0.6"]
    if s == "underwater":
        return ["lowpass=f=450", "lowpass=f=450", "aecho=0.8:0.6:60:0.4", "vibrato=f=2:d=0.2"]
    if s == "megaphone":
        return ["highpass=f=600", "lowpass=f=3000", "volume=3", "asoftclip=type=hard", "volume=0.5"]
    if s == "walkie_talkie":
        return ["highpass=f=500", "lowpass=f=2600", "acrusher=bits=8:mode=log:aa=1", "volume=2", "asoftclip"]
    if s == "cave":
        return ["aecho=0.8:0.9:300|600|900:0.5|0.35|0.2", "lowpass=f=5000"]
    ratio = 2 ** ((7 if s == "chipmunk" else -6) / 12)
    return [f"asetrate={int(sr * ratio)}", f"aresample={sr}", A.atempo_chain(1 / ratio)]


class Speed(I.Op):
    """Change speed AND pitch together like a record/tape (0.5 = half speed, an octave lower)."""
    factor: float = Field(1.25, gt=0.25, le=4)


def _speed(p: Speed, dur, sr):
    return [f"asetrate={int(sr * p.factor)}", f"aresample={sr}"]


class Repair(I.Op):
    """Fix recording problems: declick (vinyl/mouth clicks), declip (distorted peaks), dehum
    (50 or 60 Hz mains hum + harmonics; set hum_hz)."""
    declick: bool = False
    declip: bool = False
    dehum: bool = False
    hum_hz: Literal[50, 60] = 50


def _repair(p: Repair, dur, sr):
    fs = []
    if p.declick:
        fs.append("adeclick")
    if p.declip:
        fs.append("adeclip")
    if p.dehum:
        for k in range(1, 5):
            fs.append(f"bandreject=f={p.hum_hz * k}:width_type=q:w=30")
    if not fs:
        raise MediaError("repair: turn on at least one of declick, declip, dehum")
    return fs


class RemoveVocals(I.Op):
    """Karaoke: cancel the centre of a stereo mix (usually the lead vocal). Works on many studio mixes,
    not on mono or live recordings."""
    keep_bass: bool = True


def _remove_vocals(p: RemoveVocals, dur, sr):
    if p.keep_bass:
        return ["aformat=channel_layouts=stereo",
                "asplit[a][b];[a]pan=stereo|c0=c0-c1|c1=c1-c0,highpass=f=150[s];[b]lowpass=f=150[l];[s][l]amix=inputs=2:normalize=0"]
    return ["aformat=channel_layouts=stereo", "pan=stereo|c0=c0-c1|c1=c1-c0"]


class Leveler(I.Op):
    """Even out loud and quiet parts over time (dynamic normalisation), great for interviews with
    a quiet and a loud speaker. strength 0-1."""
    strength: float = 0.5


def _leveler(p: Leveler, dur, sr):
    s = max(0.0, min(1.0, p.strength))
    return [f"dynaudnorm=f={int(500 - 350 * s)}:g={int(31 - 20 * s) | 1}:p=0.9:m={5 + 15 * s:.1f}"]


for _n, _m, _f in [
    ("reverb", Reverb, _reverb), ("chorus", Chorus, _chorus), ("flanger", Flanger, _flanger), ("phaser", Phaser, _phaser),
    ("tremolo", Tremolo, _tremolo), ("vibrato", Vibrato, _vibrato), ("distortion", Distortion, _distortion),
    ("gate", Gate, _gate), ("limiter", Limiter, _limiter), ("deesser", DeEsser, _deesser),
    ("stereo_widen", StereoWiden, _widen), ("pan", Pan, _pan), ("autopan", AutoPan, _autopan),
    ("voice_enhance", VoiceEnhance, _voice), ("character", Character, _character), ("speed", Speed, _speed),
    ("repair", Repair, _repair), ("remove_vocals", RemoveVocals, _remove_vocals), ("leveler", Leveler, _leveler),
]:
    _reg(_n, _m, _f)


# ---------------------------------------------------------------- tools

def split_on_silence(src: Path, out_dir: Path, stem: str, silence_db: float = -40, min_silence: float = 0.5,
                     min_length: float = 0.3, ext: str = ".wav") -> list[Path]:
    info = A.analyze(src, silence_db=silence_db, min_silence=min_silence)
    dur = float(probe(src).get("duration") or 0)
    sil = info.get("silences") or []
    cuts, t = [], 0.0
    for s in sil:
        a, b = float(s.get("start", 0)), float(s.get("end", dur))
        if a - t >= min_length:
            cuts.append((t, a))
        t = b
    if dur - t >= min_length:
        cuts.append((t, dur))
    if not cuts:
        raise MediaError("No sound found above the silence threshold; try a lower silence_db (e.g. -50)")
    outs = []
    for i, (a, b) in enumerate(cuts, 1):
        o = out_dir / f"{stem}_part{i:02d}{ext}"
        k = 2
        while o.exists():
            o = out_dir / f"{stem}_part{i:02d}-{k}{ext}"
            k += 1
        run_ffmpeg(["-ss", f"{max(0, a - 0.05):.3f}", "-i", str(src), "-t", f"{b - a + 0.1:.3f}", "-vn"]
                   + A.audio_codec_args(o) + [str(o)])
        outs.append(o)
    return outs


def loop_to(src: Path, out: Path, duration: float, fade_out: float = 2.0) -> Path:
    d = float(probe(src).get("duration") or 0)
    if d <= 0 or duration <= 0:
        raise MediaError("Need a positive duration")
    n = math.ceil(duration / d)
    af = f"afade=t=out:st={max(0, duration - fade_out):.3f}:d={fade_out}" if fade_out > 0 else "anull"
    run_ffmpeg(["-stream_loop", str(n - 1), "-i", str(src), "-t", str(duration), "-vn", "-af", af]
               + A.audio_codec_args(out) + [str(out)])
    return out


def remove_sections(src: Path, out: Path, sections: list[list[float]], crossfade: float = 0.02) -> Path:
    """Cut out [start, end] sections (seconds) and join what's left."""
    d = float(probe(src).get("duration") or 0)
    cuts = sorted((max(0.0, float(a)), min(d, float(b))) for a, b in sections)
    keep, t = [], 0.0
    for a, b in cuts:
        if b <= a:
            raise MediaError(f"Section [{a}, {b}] needs end > start")
        if a > t:
            keep.append((t, a))
        t = max(t, b)
    if t < d:
        keep.append((t, d))
    if not keep:
        raise MediaError("Nothing left after removing those sections")
    parts = [f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d={crossfade},"
             f"afade=t=out:st={max(0, b - a - crossfade):.3f}:d={crossfade}[k{i}]" for i, (a, b) in enumerate(keep)]
    parts.append("".join(f"[k{i}]" for i in range(len(keep))) + f"concat=n={len(keep)}:v=0:a=1[aout]")
    run_ffmpeg(["-i", str(src), "-filter_complex", ";".join(parts), "-map", "[aout]"] + A.audio_codec_args(out) + [str(out)])
    return out


def spectrogram(src: Path, out: Path, width: int = 1600, height: int = 600) -> Path:
    run_ffmpeg(["-i", str(src), "-lavfi", f"showspectrumpic=s={width}x{height}:legend=1:scale=log:color=intensity",
                str(out)])
    return out
