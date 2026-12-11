"""Speech tools. The real Whisper model and system voices aren't available in CI, so these use stand-ins that
behave like them and check everything around them (timings, captions, rendering, file handling)."""

import os
import stat
import sys
import types
from types import SimpleNamespace as NS

import pytest

from ai_media_toolkit import speech as S
from conftest import out_path

WORDS = [("Hello", 0.2, 0.6), ("there", 0.6, 1.0), ("friends.", 1.0, 1.5), ("This", 2.0, 2.3), ("is", 2.3, 2.5),
         ("a", 2.5, 2.6), ("test", 2.6, 3.0)]


class FakeModel:
    def __init__(self, name, **kw):
        self.name = name

    def transcribe(self, path, **kw):
        assert kw.get("word_timestamps")
        segs = [NS(start=0.2, end=1.5, text=" Hello there friends.", words=[NS(word=" " + w, start=a, end=b) for w, a, b in WORDS[:3]]),
                NS(start=2.0, end=3.0, text=" This is a test", words=[NS(word=" " + w, start=a, end=b) for w, a, b in WORDS[3:]])]
        return iter(segs), NS(language="en", duration=4.0)


@pytest.fixture
def fake_whisper(monkeypatch):
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    S._MODEL_CACHE.clear()
    yield
    S._MODEL_CACHE.clear()


def test_missing_extra_gives_install_hint(monkeypatch, call):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    S._MODEL_CACHE.clear()
    with pytest.raises(Exception, match="transcribe"):
        call("audio_transcribe", input="inputs/clip1.mp4")


def test_transcribe_and_cues(fake_whisper, call):
    r = call("audio_transcribe", input="inputs/clip1.mp4", model="tiny")
    assert r["text"] == "Hello there friends. This is a test" and r["word_count"] == 7
    srt = open(r["srt"]).read()
    assert "Hello there friends." in srt and "This is a test" in srt  # split at the sentence end


@pytest.mark.parametrize("style", ["pop", "subtitles"])
def test_auto_captions(fake_whisper, call, style):
    r = call("video_auto_captions", input="inputs/clip1.mp4", style=style, model="tiny")
    i = r["info"]
    assert (i["width"], i["height"]) == (640, 360) and abs(i["duration"] - 4) < 0.2 and i["has_audio"]
    assert os.path.exists(r["srt"])


def test_speak_with_system_voice(tmp_path, monkeypatch, call):
    fake = tmp_path / "espeak-ng"
    fake.write_text("#!/bin/sh\n"
                    "while [ $# -gt 0 ]; do case $1 in -w) out=$2; shift;; esac; shift; done\n"
                    "ffmpeg -v error -y -f lavfi -i sine=frequency=200:duration=1.2 \"$out\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(S.sys, "platform", "linux")
    r = call("audio_speak", text="Welcome to the channel", rate=1.2, format="mp3")
    assert out_path(r).suffix == ".mp3" and abs(r["info"]["duration"] - 1.2) < 0.15
    with pytest.raises(Exception, match="empty"):
        call("audio_speak", text="   ")


def test_speak_without_voice_is_clear(monkeypatch, call):
    monkeypatch.setattr(S, "tts_engine", lambda: None)
    with pytest.raises(Exception, match="No text-to-speech voice"):
        call("audio_speak", text="hi")
