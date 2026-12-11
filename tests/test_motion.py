import pytest
from PIL import Image

from ai_media_toolkit import motion as M
from conftest import out_path

SCENE = {
    "width": 640, "height": 360, "fps": 24, "duration": 2,
    "background": {"gradient": ["#101020", "#302050"]},
    "layers": [
        {"type": "text", "text": "HELLO", "x": "50%", "y": "45%", "size": 80, "bold": True, "color": "white",
         "in": {"preset": "slide_up", "duration": 0.5}, "out": {"preset": "fade", "duration": 0.3}, "end": 2,
         "animate": {"rotation": [{"t": 0, "v": -10}, {"t": 0.8, "v": 0, "ease": "back_out"}],
                     "color": [{"t": 0, "v": "#ffffff"}, {"t": 1.5, "v": "#ff3d71"}]}},
        {"type": "rect", "x": "50%", "y": "65%", "width": 200, "height": 6, "color": "#ff3d71",
         "animate": {"scale_x": [{"t": 0, "v": 0}, {"t": 0.6, "v": 1, "ease": "expo_out"}]}},
        {"type": "ellipse", "x": 80, "y": 80, "width": 60, "height": 60, "color": "#00f0ff", "blend_mode": "screen",
         "animate": {"x": [{"t": 0, "v": 80}, {"t": 2, "v": "90%", "ease": "ease_in_out"}]}},
        {"type": "image", "path": "inputs/logo.png", "x": 560, "y": 320, "width": 120, "in": "pop"},
        {"type": "video", "path": "inputs/clip2.mp4", "x": 120, "y": 290, "width": 160, "height": 90, "start": 0.5},
        {"type": "text", "text": "typewriter effect", "x": "50%", "y": "85%", "size": 28,
         "animate": {"reveal": [{"t": 0, "v": 0}, {"t": 1.5, "v": 1, "ease": "linear"}]}},
    ],
}


def test_keyframes_and_easing():
    keys = [{"t": 0, "v": 0}, {"t": 1, "v": 100, "ease": "linear"}]
    assert M.eval_keys(keys, 0.5) == 50 and M.eval_keys(keys, 5) == 100
    for name, f in M.EASINGS.items():
        assert abs(f(0.0)) < 1e-6 and abs(f(1.0) - 1) < 1e-6, name


def test_preview_frame_changes_over_time(ws):
    import numpy as np

    a = M.render_frame(SCENE, 0.05, ws.resolve_input)
    b = M.render_frame(SCENE, 1.5, ws.resolve_input)
    assert a.size == (640, 360)
    assert np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean() > 1


def test_render_scene(call, ws):
    scene = dict(SCENE)
    scene["audio"] = "inputs/music.wav"
    r = call("motion_render", scene=scene, output="scene.mp4")
    i = r["info"]
    assert (i["width"], i["height"]) == (640, 360) and abs(i["duration"] - 2) < 0.2 and i["has_audio"]
    img = call("motion_preview", scene=SCENE, time=1.0)
    assert img  # image content returned


@pytest.mark.parametrize("name", M.TEMPLATES)
def test_templates(call, name):
    params = {"width": 640, "height": 360, "duration": 2, "title": "Hi", "subtitle": "there", "text": "make it move",
              "logo": "inputs/logo.png", "tagline": "tag", "name": "Mik Don", "role": "Director", "from": 2}
    r = call("motion_template", name=name, params=params)
    assert out_path(r) and r["scene"]["layers"]


def test_transparent_and_gif(call):
    r = call("motion_template", name="lower_third", params={"width": 640, "height": 360, "duration": 1.5, "transparent": True})
    assert r["output"].endswith(".mov")
    r = call("motion_render", scene={**SCENE, "duration": 1}, output="anim.gif")
    assert r["output"].endswith(".gif")


def test_bad_scene_errors(call):
    with pytest.raises(Exception) as e:
        call("motion_render", scene={"layers": [{"type": "blob"}], "duration": 0.2})
    assert "layer type" in str(e.value)
    with pytest.raises(Exception) as e:
        call("motion_render", scene={"layers": [{"type": "text", "text": "x", "in": "explode"}], "duration": 0.2})
    assert "preset" in str(e.value)
