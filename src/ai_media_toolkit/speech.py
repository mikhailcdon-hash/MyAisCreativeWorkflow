"""Speech: transcription with word timings (optional faster-whisper) and text-to-speech with the computer's own voice.

Transcription needs the optional extra:  pip install "ai-media-toolkit[transcribe]"
The first run downloads the chosen Whisper model (tiny / base / small / medium / large-v3) and then works offline.

Text-to-speech uses what the computer already has: `say` on macOS, `espeak-ng`/`espeak` on Linux and the
built-in SAPI voices on Windows. No account or internet needed.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from . import audio_ops as A
from .core import MediaError, probe, run_ffmpeg

WHISPER_MODELS = ["tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v3",
                  "large-v3-turbo", "distil-large-v3"]
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _load_model(name: str):
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as e:
        raise MediaError('Transcription needs the optional extra. Install it with: pip install "ai-media-toolkit[transcribe]" '
                         '(or: pipx inject ai-media-toolkit faster-whisper)') from e
    if name not in WHISPER_MODELS and not os.path.isdir(name):
        raise MediaError(f"Unknown model {name!r}. Options: {', '.join(WHISPER_MODELS)} (or a local model folder)")
    key = (name, "cpu")
    if key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[key] = WhisperModel(name, device="auto", compute_type="int8")
        except Exception as e:  # download or load failure
            raise MediaError(f"Could not load the {name} speech model (the first use downloads it, so it needs "
                             f"internet once): {e}") from e
    return _MODEL_CACHE[key]


def transcribe(src: Path, *, model: str = "small", language: Optional[str] = None) -> dict[str, Any]:
    if not probe(src).get("has_audio"):
        raise MediaError(f"{src.name} has no audio to transcribe")
    m = _load_model(model)
    segs, info = m.transcribe(str(src), language=language, word_timestamps=True, vad_filter=True)
    segments, words = [], []
    for s in segs:
        ws = [{"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": str(w.word).strip()}
              for w in (getattr(s, "words", None) or []) if str(w.word).strip()]
        words += ws
        segments.append({"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": str(s.text).strip()})
    return {"language": getattr(info, "language", language), "duration": getattr(info, "duration", None),
            "text": " ".join(s["text"] for s in segments).strip(), "segments": segments, "words": words}


def caption_cues(result: dict[str, Any], max_words: int = 7, max_gap: float = 0.6) -> list[dict[str, Any]]:
    """Group words into short subtitle cues (break at sentence ends, pauses or max_words)."""
    words = result.get("words") or []
    if not words:
        return [dict(s) for s in result.get("segments", []) if s.get("text")]
    cues, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > max_gap):
            cues.append(cur)
            cur = []
        cur.append(w)
        if w["word"][-1:] in ".?!":
            cues.append(cur)
            cur = []
    if cur:
        cues.append(cur)
    return [{"start": c[0]["start"], "end": c[-1]["end"], "text": " ".join(w["word"] for w in c)} for c in cues]


# ------------------------------------------------------------------ text to speech

def tts_engine() -> Optional[str]:
    if sys.platform == "darwin" and shutil.which("say"):
        return "say"
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return exe
    if platform.system() == "Windows" and shutil.which("powershell"):
        return "sapi"
    return None


def list_voices() -> list[str]:
    eng = tts_engine()
    try:
        if eng == "say":
            out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=30).stdout
            return [line.split("  ")[0].strip() for line in out.splitlines() if line.strip()]
        if eng in ("espeak-ng", "espeak"):
            out = subprocess.run([eng, "--voices"], capture_output=True, text=True, timeout=30).stdout
            return [line.split()[3] for line in out.splitlines()[1:] if len(line.split()) > 3]
        if eng == "sapi":
            ps = ("Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer)"
                  ".GetInstalledVoices() | % { $_.VoiceInfo.Name }")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout
            return [v.strip() for v in out.splitlines() if v.strip()]
    except (OSError, subprocess.SubprocessError):
        return []
    return []


def speak(text: str, out: Path, tmp, *, voice: Optional[str] = None, rate: float = 1.0) -> Path:
    text = text.strip()
    if not text:
        raise MediaError("Nothing to say: text is empty")
    if not 0.3 <= rate <= 3:
        raise MediaError("rate must be between 0.3 and 3 (1 = normal speed)")
    eng = tts_engine()
    if eng is None:
        raise MediaError("No text-to-speech voice found on this computer. macOS has one built in ('say'); on Linux "
                         "install espeak-ng; on Windows the built-in voices are used.")
    raw = tmp(".aiff" if eng == "say" else ".wav")
    txt = tmp(".txt")
    txt.write_text(text, encoding="utf-8")
    try:
        if eng == "say":
            cmd = ["say", "-o", str(raw), "-r", str(int(175 * rate)), "-f", str(txt)]
            if voice:
                cmd[1:1] = ["-v", voice]
        elif eng in ("espeak-ng", "espeak"):
            cmd = [eng, "-w", str(raw), "-s", str(int(165 * rate)), "-f", str(txt)]
            if voice:
                cmd[1:1] = ["-v", voice]
        else:
            ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  + (f"$s.SelectVoice('{voice.replace(chr(39), '')}'); " if voice else "")
                  + f"$s.Rate = {max(-10, min(10, int(round((rate - 1) * 10))))}; "
                  + f"$s.SetOutputToWaveFile('{raw}'); $s.Speak([IO.File]::ReadAllText('{txt}')); $s.Dispose()")
            cmd = ["powershell", "-NoProfile", "-Command", ps]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        raise MediaError(f"Text-to-speech failed: {e}") from e
    if r.returncode != 0 or not raw.exists() or raw.stat().st_size == 0:
        hint = " Check the voice name with audio_voices." if voice else ""
        raise MediaError(f"Text-to-speech failed: {(r.stderr or r.stdout or '').strip()[-300:]}{hint}")
    run_ffmpeg(["-i", str(raw), "-af", "aformat=sample_rates=48000:channel_layouts=mono"] + A.audio_codec_args(out) + [str(out)])
    return out
