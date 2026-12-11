import pytest

from ai_media_toolkit import audio_ops as A
from conftest import out_path

AOPS = {
    "volume": {"db": -3}, "normalize": {"target_lufs": -16}, "fade": {"fade_in": 0.5, "fade_out": 0.5},
    "tempo": {"factor": 1.5}, "pitch": {"semitones": 3}, "eq": {"bass": 4, "treble": -2, "highpass": 80},
    "denoise": {"strength": 10}, "echo": {"preset": "hall"}, "compress": {}, "trim_silence": {},
    "reverse": {}, "channels": {"layout": "mono"}, "sample_rate": {"rate": 22050}, "lofi": {"style": "telephone"},
    "reverb": {"preset": "hall"}, "chorus": {}, "flanger": {}, "phaser": {}, "tremolo": {}, "vibrato": {},
    "distortion": {"style": "bitcrush"}, "gate": {}, "limiter": {}, "deesser": {}, "stereo_widen": {},
    "pan": {"position": -0.5}, "autopan": {}, "voice_enhance": {}, "character": {"style": "robot"},
    "speed": {"factor": 1.25}, "repair": {"dehum": True}, "remove_vocals": {}, "leveler": {},
}


def test_every_audio_op_is_covered():
    assert set(AOPS) == set(A.AUDIO_OPS)


@pytest.mark.parametrize("name", sorted(AOPS))
def test_audio_op(call, name):
    r = call("audio_edit", input="inputs/music.wav", operations=[{"op": name, **AOPS[name]}], format="wav")
    assert out_path(r).suffix == ".wav" and r["info"]["duration"] > 0.5
    if name == "tempo":
        assert abs(r["info"]["duration"] - 4) < 0.2


def test_audio_tools(call):
    r = call("audio_edit", input="inputs/clip1.mp4", operations=[{"op": "normalize"}], start=1, end=3, format="mp3")
    assert abs(r["info"]["duration"] - 2) < 0.15
    r = call("audio_mix", tracks=[{"path": "inputs/music.wav", "volume": 0.5},
                                  {"path": "inputs/voice.wav", "start": 1.0, "fade_in": 0.2, "fade_out": 0.3}])
    assert abs(r["info"]["duration"] - 6) < 0.2
    r = call("audio_concat", inputs=["inputs/voice.wav", "inputs/voice.wav"], crossfade=0.5)
    assert abs(r["info"]["duration"] - 3.5) < 0.15
    for kind in ("tone", "silence", "pink_noise"):
        r = call("audio_generate", kind=kind, duration=1.5)
        assert abs(r["info"]["duration"] - 1.5) < 0.1
    a = call("audio_analyze", input="inputs/music.wav")
    assert a["integrated_lufs"] is not None and a["max_volume_db"] <= 0.5
    b = call("audio_beats", input="inputs/music.wav")
    assert b["count"] >= 8 and b["estimated_bpm"] and 100 < b["estimated_bpm"] < 140, b
    r = call("audio_waveform", input="inputs/music.wav", width=800, height=200)
    assert r["info"]["width"] == 800
