"""Colour page tools: node grading with windows, qualifiers, tracking and keyframes; object tracking; scopes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import frame_engine as FE
from ai_media_toolkit.core import MediaError, probe

from conftest import ff, out_path


@pytest.fixture(scope="module")
def moving(ws) -> str:
    """A 120 px patterned square moving across a flat blue frame: x = 100 + 200t, y = 200 + 60t."""
    p = ws.project_dir / "inputs" / "moving_square.mp4"
    if not p.exists():
        ff("-f", "lavfi", "-i", "color=c=0x1e4b82:size=1280x720:rate=30:duration=3",
           "-f", "lavfi", "-i", "testsrc2=size=120x120:rate=30:duration=3",
           "-f", "lavfi", "-i", "sine=frequency=500:duration=3",
           "-filter_complex", "[0][1]overlay=x='100+200*t':y='200+60*t'[v]", "-map", "[v]", "-map", "2:a",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return "inputs/moving_square.mp4"


def frame_at(path: Path, t: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t}", "-i", str(path),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    info = probe(path)
    return np.frombuffer(raw, np.uint8).reshape(int(info["height"]), int(info["width"]), 3)


def test_keyframes_interpolate():
    spec = {"keyframes": [{"t": 0, "v": 0}, {"t": 2, "v": 1}, {"t": 4, "v": 1, "ease": "step"}]}
    assert FE.at_time(spec, -1) == 0
    assert FE.at_time(spec, 1) == pytest.approx(0.5)
    assert FE.at_time(spec, 9) == 1
    eased = [{"t": 0, "v": 0}, {"t": 1, "v": 10, "ease": "ease_in"}]
    assert FE.at_time(eased, 0.5) < 5  # eases in slowly
    nested = {"op": "adjust", "exposure": eased, "contrast": 0.2}
    assert FE.at_time(nested, 1.0) == {"op": "adjust", "exposure": 10, "contrast": 0.2}
    with pytest.raises(MediaError):
        FE.check_keyframes([{"t": 0, "v": 0, "ease": "wobble"}])


def test_grade_global_keyframed(call, ws):
    r = call("video_grade", input="inputs/clip1.mp4", end=2, preset="ultrafast", nodes=[
        {"name": "fade to bright", "operations": [
            {"op": "adjust", "brightness": {"keyframes": [{"t": 0, "v": 0}, {"t": 1.9, "v": 0.5}]}}]}])
    out = out_path(r)
    info = probe(out)
    assert info["has_audio"] and abs(info["duration"] - 2) < 0.15 and r["frames"] in (59, 60, 61)
    src = ws.project_dir / "inputs" / "clip1.mp4"
    early = frame_at(out, 0.05).mean() - frame_at(src, 0.05).mean()
    late = frame_at(out, 1.85).mean() - frame_at(src, 1.85).mean()
    assert abs(early) < 6 and late > 25  # brightness ramps in over time


def test_grade_window_qualifier_and_mix(call, ws):
    r = call("video_grade", input="inputs/clip1.mp4", end=1, preset="ultrafast", nodes=[
        {"name": "left half darker", "window": {"kind": "rect", "x": 0, "y": 0, "width": "50%", "height": "100%"},
         "operations": [{"op": "adjust", "brightness": -0.6}]},
        {"name": "desaturate brights", "qualifier": {"kind": "luminance", "low": 0.75, "high": 1.0},
         "operations": [{"op": "adjust", "saturation": -1}], "mix": 0.5},
        {"name": "off", "enabled": False, "operations": [{"op": "invert"}]}])
    out = out_path(r)
    a, b = frame_at(ws.project_dir / "inputs" / "clip1.mp4", 0.5).astype(float), frame_at(out, 0.5).astype(float)
    left = b[:, :300].mean() - a[:, :300].mean()
    right = b[:, 340:].mean() - a[:, 340:].mean()
    assert left < -20 and abs(right) < 12


def test_grade_tracked_window_follows(call, moving, ws):
    r = call("video_grade", input=moving, preset="ultrafast", nodes=[
        {"window": {"kind": "rect", "x": 100, "y": 200, "width": 120, "height": 120}, "track": True,
         "operations": [{"op": "adjust", "exposure": 2}]}])
    out = out_path(r)
    assert r["tracked_nodes"] == [1]
    src = ws.project_dir / moving
    t = 2.0
    cx, cy = int(100 + 200 * t + 60), int(200 + 60 * t + 60)
    a, b = frame_at(src, t).astype(float), frame_at(out, t).astype(float)
    inside = b[cy - 30:cy + 30, cx - 30:cx + 30].mean() - a[cy - 30:cy + 30, cx - 30:cx + 30].mean()
    start_spot = b[230:290, 130:190].mean() - a[230:290, 130:190].mean()  # where the square began
    assert inside > 20 and abs(start_spot) < 6


def test_grade_preview_returns_image(call):
    res = call("video_grade", input="inputs/clip1.mp4", preview_at=1.0,
               nodes=[{"operations": [{"op": "filter", "name": "grayscale"}]}])
    blocks = res if isinstance(res, (list, tuple)) else [res]
    assert any(getattr(b, "type", "") == "image" for b in blocks)


@pytest.mark.parametrize("nodes,msg", [
    ([], "at least one node"),
    ([{"operations": [{"op": "crop", "width": 10, "height": 10}]}], "changes the frame size"),
    ([{"operations": [{"op": "adjust"}], "track": True}], "track needs a window"),
    ([{"operations": [{"op": "adjust", "exposure": 1}], "windw": {}}], "windw"),
    ([{"operations": [{"op": "adjust", "exposure": [{"t": "soon", "v": 1}]}]}], "Keyframe times"),
    ([{"operations": [{"op": "adjust", "exposur": 1}]}], "exposure"),
])
def test_grade_errors_are_clear(call, nodes, msg):
    with pytest.raises(Exception) as e:
        r = call("video_grade", input="inputs/clip1.mp4", end=0.5, nodes=nodes)
        if isinstance(r, list) and r and getattr(r[0], "text", None):
            raise RuntimeError(r[0].text)
    assert msg.lower() in str(e.value).lower()


def test_track_moving_square(call, moving):
    r = call("video_track", input=moving, x=100, y=200, width=120, height=120, every=0.5)
    keys = r["keyframes"]
    assert r["average_confidence"] > 0.6
    for k in keys:
        t = k["t"]
        assert abs(k["cx"] - (160 + 200 * t)) < 6, k
        assert abs(k["cy"] - (260 + 60 * t)) < 6, k
    # percent boxes work too
    r2 = call("video_track", input=moving, x="7.8125%", y="27.78%", width="9.375%", height="16.67%", end=1)
    last = r2["keyframes"][-1]
    assert last["t"] <= 1.0 and abs(last["cx"] - (160 + 200 * last["t"])) < 6


def test_track_rejects_flat_or_outside_box(call, moving):
    with pytest.raises(Exception) as e:
        call("video_track", input=moving, x=1000, y=20, width=100, height=100)
    assert "flat" in str(e.value).lower() or "nothing" in str(e.value).lower()
    with pytest.raises(Exception):
        call("video_track", input=moving, x=1250, y=700, width=200, height=200)


def _scope_numbers(res) -> dict:
    blocks = res if isinstance(res, (list, tuple)) else [res]
    assert any(getattr(b, "type", "") == "image" for b in blocks)
    text = next(b.text for b in blocks if getattr(b, "type", "") == "text")
    return json.loads(text)


def test_scopes_image_and_video(call, ws):
    inputs = ws.project_dir / "inputs"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(inputs / "blown.png")
    n = _scope_numbers(call("media_scopes", input="inputs/blown.png"))
    assert n["clipped_highlights_percent"] > 90 and any("clipping" in h for h in n["hints"])
    Image.new("RGB", (400, 300), (40, 60, 150)).save(inputs / "bluecast.png")
    n = _scope_numbers(call("media_scopes", input="inputs/bluecast.png"))
    assert n["colour_cast"] == "blue" and n["channel_averages"]["b"] > n["channel_averages"]["r"]
    skin = np.zeros((300, 400, 3), np.uint8)
    skin[:] = (205, 150, 120)
    Image.fromarray(skin).save(inputs / "skin.png")
    n = _scope_numbers(call("media_scopes", input="inputs/skin.png"))
    assert "skin_tones" in n and abs(n["skin_tones"]["off_skin_line_degrees"]) < 15
    n = _scope_numbers(call("media_scopes", input="inputs/clip1.mp4", time=1.0))
    assert Path(n["scope_sheet"]).exists() and 0 <= n["luma_percent"]["average"] <= 100
    with pytest.raises(Exception):
        call("media_scopes", input="inputs/music.wav")
