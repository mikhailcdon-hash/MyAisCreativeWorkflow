import subprocess

import pytest

from conftest import ff, out_path


def test_speed_changes_length(call):
    r = call("audio_edit", input="inputs/music.wav", operations=[{"op": "speed", "factor": 2}], format="wav")
    assert abs(r["info"]["duration"] - 3) < 0.2


def test_pan_moves_sound_left(call, ws):
    r = call("audio_edit", input="inputs/voice.wav", operations=[{"op": "pan", "position": -1}], format="wav")
    p = out_path(r)
    stats = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(p), "-af", "astats=measure_overall=none:measure_perchannel=RMS_level",
                            "-f", "null", "-"], capture_output=True, text=True).stderr
    levels = [float(l.split(":")[-1]) if "inf" not in l else -999 for l in stats.splitlines() if "RMS level dB" in l]
    assert len(levels) == 2 and levels[0] > levels[1] + 20, levels


def test_voice_enhance_hits_loudness(call):
    r = call("audio_edit", input="inputs/voice.wav", operations=[{"op": "voice_enhance", "target_lufs": -16}], format="wav")
    a = call("audio_analyze", input=r["output"])
    assert abs(a["integrated_lufs"] + 16) < 2.5, a


def test_split_on_silence(call, ws):
    ff("-f", "lavfi", "-i", "sine=frequency=300:duration=5", "-af",
       "volume='if(between(t,1,2)+between(t,3.2,4),0,1)':eval=frame", str(ws.project_dir / "inputs" / "phrases.wav"))
    r = call("audio_split_silence", input="inputs/phrases.wav", min_silence=0.5)
    assert len(r["outputs"]) == 3, r


def test_loop_cut_batch_spectrogram(call):
    r = call("audio_loop", input="inputs/voice.wav", duration=7, fade_out=1)
    assert abs(r["info"]["duration"] - 7) < 0.15
    r = call("audio_cut", input="inputs/music.wav", remove=[[1, 2], [4, 4.5]])
    assert abs(r["info"]["duration"] - 4.5) < 0.15
    r = call("audio_batch", inputs=["inputs/*.wav"], operations=[{"op": "normalize"}], format="mp3",
             output_folder="batch_audio")
    assert len(r["outputs"]) >= 2 and not r["errors"]
    img = call("audio_spectrogram", input="inputs/music.wav")
    assert img


def test_bad_audio_params_are_clear(call):
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="speed"):
        call("audio_edit", input="inputs/voice.wav", operations=[{"op": "speed", "factor": 10}])
    with pytest.raises(ToolError):
        call("audio_cut", input="inputs/voice.wav", remove=[[5, 1]])
