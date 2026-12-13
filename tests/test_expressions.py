"""After Effects-style expressions on animated values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_media_toolkit import expressions as EX
from ai_media_toolkit import frame_engine as FE
from ai_media_toolkit import motion as M
from ai_media_toolkit.core import MediaError


def test_maths_time_and_value():
    assert EX.evaluate("time * 90", 2.0) == 180
    assert EX.evaluate("value + 10", 1.0, 5) == 15
    assert EX.evaluate("Math.sin(time * Math.PI / 2)", 1.0) == pytest.approx(1.0)
    assert EX.evaluate("value + [10, 0]", 0, [100, 50]) == [110, 50]
    assert EX.evaluate("time > 1 && time < 3", 2) == 1.0
    assert EX.evaluate("1 if time > 1 else 0", 2) == 1
    assert EX.evaluate("linear(time, 0, 2, 0, 100)", 1) == 50
    assert EX.evaluate("linear(time, 0, 2, 0, 100)", 5) == 100
    assert EX.evaluate("ease(time, 0, 2, 0, 100)", 1) == pytest.approx(50)
    assert EX.evaluate("clamp(value, 0, 1)", 0, 3) == 1
    assert EX.evaluate("posterize(time, 4)", 0.6) == 0.5
    assert EX.evaluate("frame", 1.0, extra={"fps": 25}) == 25


def test_wiggle_is_smooth_bounded_and_repeatable():
    vals = [EX.evaluate("wiggle(2, 10)", t / 30, 100) for t in range(300)]
    assert all(90 <= v <= 110 for v in vals)
    assert max(vals) - min(vals) > 5  # it actually moves
    assert max(abs(a - b) for a, b in zip(vals, vals[1:])) < 3  # smooth, not jumpy
    assert vals == [EX.evaluate("wiggle(2, 10)", t / 30, 100) for t in range(300)]
    xy = EX.evaluate("wiggle(3, 20)", 0.7, [500, 300])
    assert len(xy) == 2 and xy[0] - 500 != xy[1] - 300  # each axis wiggles on its own


def test_loops_repeat_keyframes():
    keys = [{"t": 0, "v": 0}, {"t": 1, "v": 10}]
    spec = {"keyframes": keys, "expression": "loop_out('cycle')"}
    assert FE.at_time(spec, 0.5) == pytest.approx(5)
    assert FE.at_time(spec, 2.5) == pytest.approx(5)
    spec["expression"] = "loop_out('pingpong')"
    assert FE.at_time(spec, 1.25) == pytest.approx(7.5)
    spec["expression"] = "loop_out('offset')"
    assert FE.at_time(spec, 2.5) == pytest.approx(25)
    spec["expression"] = "loop_out('continue')"
    assert FE.at_time(spec, 3) == pytest.approx(30, rel=0.02)
    spec["expression"] = "value_at(time - 0.5)"
    assert FE.at_time(spec, 1.0) == pytest.approx(5)


def test_grade_and_motion_layers_use_expressions():
    node = {"operations": [{"op": "adjust", "brightness": {"value": 0.2, "expression": "value * 2"}}]}
    FE.check_keyframes(node)
    assert FE.at_time(node, 1)["operations"][0]["brightness"] == pytest.approx(0.4)
    layer = {"type": "rect", "x": 200, "y": 100, "width": 20, "height": 20,
             "animate": {"x": "value + time * 100", "rotation": {"expression": "wiggle(1, 30)"}}}
    st = M.layer_state(layer, 1.5, 640, 360)
    assert st["x"] == pytest.approx(350)
    assert -30 <= st["rotation"] <= 30
    pct = {"type": "rect", "x": "50%", "animate": {"x": "value"}}
    assert M.layer_state(pct, 0, 640, 360)["x"] == pytest.approx(320)


def test_render_with_wiggle(call):
    scene = {"width": 320, "height": 180, "fps": 10, "duration": 1, "background": "#000000",
             "layers": [{"type": "rect", "width": 30, "height": 30, "color": "#ffffff",
                         "animate": {"x": "wiggle(4, 60)", "y": "90"}}]}
    r = call("motion_render", scene=scene, output="wiggle.mp4")
    assert r["ok"]
    a = np.asarray(M.render_frame(scene, 0.1, None).convert("L"), float)
    b = np.asarray(M.render_frame(scene, 0.8, None).convert("L"), float)
    cx = lambda im: (im.sum(0) * np.arange(im.shape[1])).sum() / im.sum()
    assert abs(cx(a) - cx(b)) > 2  # the box moved


def test_unsafe_or_broken_expressions_are_refused():
    for bad in ["__import__('os')", "open('x')", "().__class__", "value.real", "[x for x in range(9)]",
                "lambda: 1"]:
        with pytest.raises(MediaError):
            EX.evaluate(bad, 0, 1)
    with pytest.raises(MediaError, match="isn't known"):
        EX.evaluate("speed * 2", 0)
    with pytest.raises(MediaError, match="valid maths"):
        EX.evaluate("1 +", 0)
    with pytest.raises(MediaError):
        EX.evaluate("9 ** 9 ** 9", 0)  # floats overflow instead of running for ever
    with pytest.raises(MediaError, match="limited"):
        EX.evaluate("1+" * 400 + "1", 0)
    with pytest.raises(MediaError, match="loop type"):
        FE.at_time({"keyframes": [{"t": 0, "v": 0}, {"t": 1, "v": 1}], "expression": "loop_out('spin')"}, 3)
    assert math.isfinite(EX.evaluate("sqrt(abs(value))", 0, -16))
