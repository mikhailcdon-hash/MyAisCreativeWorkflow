import pytest

from ai_media_toolkit import audio_ops as A
from ai_media_toolkit.core import probe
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


# ---------------------------------------------------------------- multitrack mixing and noise prints

def _mean_db(path, a, b, pre=None):
    import subprocess as sp

    af = (pre + "," if pre else "") + f"atrim={a}:{b},volumedetect"
    o = sp.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", af, "-f", "null", "-"],
               capture_output=True, text=True).stderr
    return float(next(l for l in o.splitlines() if "mean_volume" in l).split("mean_volume:")[1].split()[0])


def test_multitrack_mixer(call, ws):
    r = call("audio_mix", tracks=[
        {"name": "voice", "path": "inputs/voice.wav", "start": 2, "operations": [{"op": "eq", "highpass": 100},
                                                                               {"op": "compress"}], "pan": -0.3},
        {"name": "music", "path": "inputs/music.wav", "duck_under": "voice", "duck_db": 15,
         "volume": [{"t": 0, "v": 1.0}, {"t": 5, "db": -6}]},
        {"path": "inputs/clip1.mp4", "mute": True},
    ], loudness=-16, master_operations=[{"op": "eq", "treble": 1}])
    p = out_path(r)
    assert abs(r["info"]["duration"] - 6) < 0.3
    # Ducking: measure only the music's 220 Hz tone (the voice is 330 Hz), with and without ducking.
    plain = out_path(call("audio_mix", tracks=[{"name": "v", "path": "inputs/voice.wav", "start": 2},
                                               {"path": "inputs/music.wav"}], output="plain.wav"))
    ducked = out_path(call("audio_mix", tracks=[{"name": "v", "path": "inputs/voice.wav", "start": 2},
                                                {"path": "inputs/music.wav", "duck_under": "v", "duck_db": 18}],
                           output="ducked_ref.wav"))
    music_before = _mean_db(ducked, 0.2, 1.8, "bandpass=f=220:width_type=h:w=40")
    assert music_before == pytest.approx(_mean_db(plain, 0.2, 1.8, "bandpass=f=220:width_type=h:w=40"), abs=1.5)
    under_voice = _mean_db(ducked, 2.5, 3.8, "bandpass=f=220:width_type=h:w=40")
    assert under_voice < _mean_db(plain, 2.5, 3.8, "bandpass=f=220:width_type=h:w=40") - 4  # music dips under the voice
    assert p.exists()


def test_mixer_solo_automation_and_errors(call):
    r = call("audio_mix", tracks=[{"path": "inputs/music.wav", "solo": True},
                                  {"path": "inputs/voice.wav", "volume": [{"t": 0, "db": -40}, {"t": 1, "v": 1}]}])
    assert abs(r["info"]["duration"] - 6) < 0.3
    with pytest.raises(Exception) as e:
        call("audio_mix", tracks=[{"path": "inputs/music.wav", "volum": 2}])
    assert "volume" in str(e.value)
    with pytest.raises(Exception) as e:
        call("audio_mix", tracks=[{"path": "inputs/music.wav", "duck_under": "nobody"}])
    assert "duck_under" in str(e.value)
    with pytest.raises(Exception) as e:
        call("audio_mix", tracks=[{"path": "inputs/music.wav", "mute": True}])
    assert "muted" in str(e.value)


def test_noise_reduction_from_noise_print(call, ws):
    from conftest import ff

    noisy = ws.project_dir / "inputs" / "noisy_voice.wav"
    ff("-f", "lavfi", "-i", "anoisesrc=d=4:c=pink:a=0.05", "-f", "lavfi", "-i", "sine=f=440:d=4",
       "-filter_complex", "[1]volume='if(lt(t,1.5),0,1)':eval=frame[s];[0][s]amix=normalize=0", str(noisy))
    r = call("audio_noise_reduction", input="inputs/noisy_voice.wav", noise_start=0, noise_end=1.2)
    p = out_path(r)
    assert _mean_db(p, 0.2, 1.4) < _mean_db(noisy, 0.2, 1.4) - 8  # the hiss is much quieter
    assert abs(_mean_db(p, 2, 4) - _mean_db(noisy, 2, 4)) < 1.5  # the tone is kept
    r = call("audio_noise_reduction", input="inputs/noisy_voice.wav")  # learn from the quietest parts
    assert _mean_db(out_path(r), 0.2, 1.4) < _mean_db(noisy, 0.2, 1.4) - 4
    r = call("audio_noise_reduction", input="inputs/clip1.mp4")  # a video keeps its picture
    v = out_path(r)
    assert v.suffix == ".mp4" and probe(v)["has_video"]
    with pytest.raises(Exception):
        call("audio_noise_reduction", input="inputs/noisy_voice.wav", noise_start=2, noise_end=1)
