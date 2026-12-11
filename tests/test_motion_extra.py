import numpy as np
import pytest

from ai_media_toolkit import motion as M
from ai_media_toolkit import motion_extra as MX
from conftest import out_path


def frame(layers, t=1.0, **scene):
    return np.asarray(M.render_frame({"width": 320, "height": 180, "background": "#000000", "layers": layers, **scene},
                                     t, lambda p: p).convert("RGB"), np.int16)


def test_number_format():
    assert MX.format_number(12500, 0, ",", "$", "+") == "$12,500+"
    assert MX.format_number(-3.14159, 2) == "-3.14"
    assert MX.format_number(1234567.5, 1, ".") == "1.234.567,5"


def test_counter_counts_up():
    layer = {"type": "counter", "from": 0, "to": 1000, "count_duration": 1, "ease": "linear", "size": 40}
    st0 = M.layer_state(layer, 0.0, 320, 180)
    st1 = M.layer_state(layer, 1.0, 320, 180)
    a = MX._counter(layer, st0, None)
    b = MX._counter(layer, st1, None)
    assert b.width > a.width  # "1,000" is wider than "0"


@pytest.mark.parametrize("layer", [
    {"type": "polygon", "sides": 6, "width": 80},
    {"type": "polygon", "star": True, "sides": 5, "width": 80, "gradient": ["#ff0000", "#0000ff"]},
    {"type": "ring", "width": 100, "progress": 0.5},
    {"type": "arrow", "from": [20, 20], "to": [300, 160]},
    {"type": "path", "points": [[10, 10], [160, 170], [310, 10]], "stroke_width": 6},
    {"type": "particles", "kind": "confetti", "origin": ["50%", "90%"], "end": 3},
    {"type": "particles", "kind": "snow"}, {"type": "particles", "kind": "sparkles"},
    {"type": "particles", "kind": "bubbles"}, {"type": "particles", "kind": "embers"},
    {"type": "particles", "kind": "rain"}, {"type": "particles", "kind": "hearts"},
])
def test_new_layers_draw_something(layer):
    assert frame([layer]).mean() > 0.1


def test_progress_and_draw_on_animate():
    ring = {"type": "ring", "width": 120, "track_color": None, "animate": {"progress": [{"t": 0, "v": 0}, {"t": 1, "v": 1}]}}
    assert frame([ring], 0.25).mean() < frame([ring], 0.9).mean()
    path = {"type": "path", "points": [[10, 90], [310, 90]], "smooth": False,
            "animate": {"progress": [{"t": 0, "v": 0.1}, {"t": 1, "v": 1}]}}
    a, b = frame([path], 0.0), frame([path], 1.0)
    assert a[:, 200:].sum() == 0 and b[:, 200:].sum() > 0


def test_shadow_and_glow_spread_beyond_shape():
    box = {"type": "rect", "width": 60, "height": 60, "color": "white"}
    plain = frame([box])
    glow = frame([{**box, "glow": {"color": "#00ff00", "radius": 10}}])
    shadow = frame([{**box, "drop_shadow": {"offset": [20, 20], "blur": 3, "color": [255, 0, 0, 255]}}])
    assert glow[:, :, 1].astype(bool).sum() > plain[:, :, 1].astype(bool).sum()
    assert shadow[125, 205, 0] > 100  # red shadow below-right of the box


def test_layer_errors():
    with pytest.raises(Exception, match="kind"):
        frame([{"type": "particles", "kind": "lava"}])
    with pytest.raises(Exception, match="sides"):
        frame([{"type": "polygon", "sides": 2}])
    with pytest.raises(Exception, match="2 points"):
        frame([{"type": "path", "points": [[1, 1]]}])


def test_captions_from_srt_and_overlay(call):
    r = call("motion_template", name="word_captions", params={"srt": "inputs/subs.srt", "width": 640, "height": 360})
    assert r["output"].endswith(".mov") and r["info"]["duration"] >= 3.4
    words = [L["text"] for L in r["scene"]["layers"]]
    assert "HELLO" in words and "SECOND" in words
    r = call("motion_template", name="news_ticker", params={"video": "inputs/clip1.mp4", "width": 640, "height": 360,
                                                            "duration": 2, "items": ["one", "two"]})
    assert out_path(r).suffix == ".mp4"
