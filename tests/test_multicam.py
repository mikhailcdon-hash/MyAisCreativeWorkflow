"""Multicam: sync angles by sound and cut between them."""
import subprocess

import numpy as np
import pytest

from ai_media_toolkit.core import find_tools, probe
from conftest import ff, out_path


@pytest.fixture(scope="module")
def angles(ws):
    """One 'recording' (random clicks) seen by two cameras: angle 1 is red, angle 2 is blue and started 1.2 s
    later. Each camera also has its own speaker: angle 1 is loud in the first half, angle 2 in the second."""
    d = ws.project_dir / "inputs"
    master = d / "mc_master.wav"
    if not master.exists():
        rng = np.random.default_rng(3)
        sr = 16000
        x = np.zeros(sr * 10, np.float32)
        for t in rng.uniform(0, 9.8, 40):
            i = int(t * sr)
            x[i:i + 400] += rng.normal(0, 0.6, 400).astype(np.float32) * np.exp(-np.arange(400) / 80)
        a1, a2 = x.copy() * 0.3, x.copy() * 0.3
        tone = 0.4 * np.sin(2 * np.pi * 300 * np.arange(sr * 5) / sr).astype(np.float32)
        a1[: sr * 5] += tone  # person 1 talks near camera 1 in the first 5 s
        a2[sr * 5:] += tone  # person 2 near camera 2 after that
        import wave
        for name, sig, skip in [("mc_a1.wav", a1, 0), ("mc_a2.wav", a2, int(1.2 * sr))]:
            with wave.open(str(d / name), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
                w.writeframes((np.clip(sig[skip:], -1, 1) * 32767).astype(np.int16).tobytes())
        master.write_bytes(b"x")
        ff("-f", "lavfi", "-i", "color=c=red:size=320x180:rate=15:duration=10", "-i", str(d / "mc_a1.wav"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(d / "cam1.mp4"))
        ff("-f", "lavfi", "-i", "color=c=blue:size=640x360:rate=15:duration=8.8", "-i", str(d / "mc_a2.wav"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(d / "cam2.mp4"))
    return ["inputs/cam1.mp4", "inputs/cam2.mp4"]


def _colour(path, t):
    raw = subprocess.run([find_tools().ffmpeg, "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                          "-vf", "scale=8:8", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    px = np.frombuffer(raw, np.uint8).reshape(-1, 3).mean(0)
    return "red" if px[0] > px[2] else "blue"


def test_multicam_sync_and_auto_switch(call, angles):
    r = call("video_multicam", inputs=angles, min_shot=1.0)
    mc = r["multicam"]
    assert abs(mc["offsets"][1] - 1.2) < 0.05
    assert mc["sync_confidence"][1] > 0.3
    out = out_path(r)
    info = probe(out)
    assert info["width"] == 320 and info["has_audio"]
    assert abs(info["duration"] - (mc["span"][1] - mc["span"][0])) < 0.3
    # follows the speaker: camera 1 early, camera 2 late
    assert _colour(out, 2.0) == "red" and _colour(out, 7.5) == "blue"
    assert [s["angle"] for s in mc["shots"]][:2] == [1, 2]


def test_multicam_manual_cuts_and_cycle(call, angles):
    r = call("video_multicam", inputs=angles, cuts=[{"at": 0, "angle": 2}, {"at": 4, "angle": 1}, {"at": 6, "angle": 2}])
    out = out_path(r)
    shots = r["multicam"]["shots"]
    assert [s["angle"] for s in shots] == [1, 2, 1, 2]  # angle 2 only exists from 1.2 s, so angle 1 fills in
    assert abs(shots[1]["start"] - 1.2) < 0.05
    t = shots[-2]["start"] + 0.5
    assert _colour(out, t) == "red"
    c = call("video_multicam", inputs=angles, mode="cycle", every=2, offsets=[0, 1.2])
    assert len(c["multicam"]["shots"]) >= 4


def test_multicam_errors(call, angles):
    for kw, msg in [({"inputs": angles[:1]}, "two"), ({"inputs": angles, "cuts": [{"at": 1, "angle": 5}]}, "angle"),
                    ({"inputs": angles, "mode": "wild"}, "mode"), ({"inputs": angles, "offsets": [0]}, "offsets"),
                    ({"inputs": angles, "audio_from": 3}, "audio_from")]:
        with pytest.raises(Exception, match=msg):
            call("video_multicam", **kw)
