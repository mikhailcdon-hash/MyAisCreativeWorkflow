import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit.core import probe
from conftest import out_path


def frame(call, path, t):
    r = call("video_extract_frames", input=path, times=[t])
    return np.asarray(Image.open(r["outputs"][0] if "outputs" in r else r["output"]).convert("RGB"), np.float32)


def test_freeze_frame_extends_duration(call):
    r = call("video_freeze_frame", input="inputs/clip1.mp4", time=1.0, duration=1.5)
    i = probe(out_path(r))
    assert abs(i["duration"] - 5.5) < 0.3 and i["has_audio"]
    a, b = frame(call, r["output"], 1.3), frame(call, r["output"], 2.2)
    assert np.abs(a - b).mean() < 3  # frozen picture
    with pytest.raises(Exception):
        call("video_freeze_frame", input="inputs/clip1.mp4", time=99)


def test_loop_and_boomerang(call):
    r = call("video_loop", input="inputs/clip2.mp4", count=3)
    assert abs(r["info"]["duration"] - 9) < 0.4
    r = call("video_loop", input="inputs/clip2.mp4", duration=5)
    assert abs(r["info"]["duration"] - 5) < 0.3
    r = call("video_loop", input="inputs/square_silent.mp4", boomerang=True, count=1)
    assert abs(r["info"]["duration"] - 4) < 0.3


def test_speed_ramp(call):
    r = call("video_speed_ramp", input="inputs/clip1.mp4",
             segments=[{"start": 1, "end": 2, "speed": 0.5}, {"start": 2, "end": 4, "speed": 2}])
    # 1 s normal + 1 s at half speed (2 s) + 2 s at double (1 s) = 4 s
    assert abs(r["info"]["duration"] - 4) < 0.35 and r["info"]["has_audio"]
    with pytest.raises(Exception):
        call("video_speed_ramp", input="inputs/clip1.mp4", segments=[{"start": 2, "end": 1, "speed": 2}])
    with pytest.raises(Exception):
        call("video_speed_ramp", input="inputs/clip1.mp4", segments=[{"start": 0, "end": 1, "speed": 0}])


def test_thumbnails_and_batch(call):
    r = call("video_thumbnails", input="inputs/clip1.mp4", count=2, width=320)
    assert len(r["outputs"]) == 2 and Image.open(r["outputs"][0]).width == 320
    r = call("video_batch", inputs=["inputs/clip*.mp4"], operations=[{"op": "vhs"}, {"op": "resize", "width": 320}],
             output_folder="vhs", preset="ultrafast")
    assert len(r["outputs"]) == 2 and not r["errors"]


def test_reframe_modes_and_sizes(call):
    r = call("video_edit", input="inputs/clip1.mp4", preset="ultrafast",
             operations=[{"op": "reframe", "width": 360, "height": 640, "mode": "crop", "focus": 0.0}])
    assert (r["info"]["width"], r["info"]["height"]) == (360, 640)
    r = call("video_edit", input="inputs/clip1.mp4", preset="ultrafast",
             operations=[{"op": "reframe", "aspect": "1:1", "mode": "pad"}, {"op": "text", "text": "Square"}])
    assert r["info"]["width"] == r["info"]["height"]


def test_redact_blurs_only_the_box(call):
    r = call("video_edit", input="inputs/clip1.mp4", preset="ultrafast",
             operations=[{"op": "redact", "regions": [{"x": 0, "y": 0, "width": 320, "height": 360}], "style": "solid"}])
    f = frame(call, r["output"], 1.0)
    assert f[:, :300].mean() < 10 and f[:, 340:].mean() > 40
