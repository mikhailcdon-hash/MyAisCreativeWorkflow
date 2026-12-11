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


# ---------------------------------------------------------------- compositing (multi-track, After Effects-style)

def _px(im, x, y):
    return im.convert("RGB").getpixel((x, y))


def test_layer_effects_masks_and_mattes(call):
    """Per-layer photo effects with keyframes, layer masks, and track mattes (video inside text)."""
    scene = {"width": 640, "height": 360, "fps": 24, "duration": 2, "background": "#000000", "layers": [
        # a red square desaturated over time by a keyframed effect
        {"type": "rect", "x": 100, "y": 100, "width": 120, "height": 120, "color": "#ff0000",
         "operations": [{"op": "adjust", "saturation": {"keyframes": [{"t": 0, "v": 0}, {"t": 1, "v": -1}]}}]},
        # a white square cut to a feathered circle by a layer mask in its own coordinates
        {"type": "rect", "x": 320, "y": 100, "width": 120, "height": 120, "color": "#ffffff",
         "mask": {"kind": "ellipse", "x": "0%", "y": "0%", "width": "100%", "height": "100%"}},
        # the matte: big text, not drawn itself
        {"name": "word", "type": "rect", "x": 520, "y": 260, "width": 100, "height": 40, "color": "#ffffff"},
        # a full-frame green layer only visible through the matte
        {"type": "rect", "x": "50%", "y": "50%", "width": 640, "height": 360, "color": "#00ff00",
         "matte": {"layer": "word", "mode": "alpha"}},
    ]}
    f0 = M.render_frame(scene, 0.0, lambda p: p)
    f1 = M.render_frame(scene, 1.5, lambda p: p)
    r0, g0, b0 = _px(f0, 100, 100)
    r1, g1, b1 = _px(f1, 100, 100)
    assert r0 > 200 and g0 < 40  # still red at the start
    assert abs(r1 - g1) < 30 and abs(g1 - b1) < 30  # grey once desaturated
    assert _px(f0, 320, 100)[0] > 240 and _px(f0, 264, 44)[0] < 30  # centre kept, corner masked away
    assert _px(f0, 520, 260) == (0, 255, 0)  # green shows through the matte
    assert _px(f0, 320, 300) == (0, 0, 0)  # and nowhere else; the matte itself isn't drawn
    inv = {**scene, "layers": scene["layers"][:3] + [{**scene["layers"][3], "matte": {"layer": "word", "mode": "alpha_inverted"}}]}
    f2 = M.render_frame(inv, 0.0, lambda p: p)
    assert _px(f2, 520, 260) == (0, 0, 0) and _px(f2, 320, 300) == (0, 255, 0)


def test_multitrack_video_with_in_points_and_audio(call, ws):
    """Two video tracks: a full-frame background clip and a picture-in-picture starting 1s into the scene from
    1s into its source, letterboxed, with its sound mixed under the music."""
    scene = {"width": 640, "height": 360, "fps": 24, "duration": 3, "layers": [
        {"type": "video", "path": "inputs/clip2.mp4", "x": "50%", "y": "50%", "width": 640, "height": 360,
         "loop": False},
        {"type": "video", "path": "inputs/clip1.mp4", "x": 480, "y": 260, "width": 240, "height": 240, "fit": "contain",
         "start": 1, "end": 3, "source_start": 1.0, "audio": True, "volume": 0.8, "loop": False,
         "mask": {"kind": "rect", "x": 0, "y": 0, "width": "100%", "height": "100%", "feather": 6}},
    ], "audio": {"path": "inputs/music.wav", "volume": 0.3}}
    r = call("motion_render", scene=scene, output="multitrack.mp4")
    p = out_path(r)
    info = M.probe(p) if hasattr(M, "probe") else None
    from ai_media_toolkit.core import probe

    info = probe(p)
    assert info["has_audio"] and abs(info["duration"] - 3) < 0.2
    f = M.render_frame(scene, 0.5, lambda q: ws.project_dir / q)
    assert _px(f, 480, 260) != _px(M.render_frame(scene, 1.5, lambda q: ws.project_dir / q), 480, 260)
    # letterboxed: the 16:9 clip in a square box leaves see-through bars above and below
    top_bar = _px(M.render_frame(scene, 1.5, lambda q: ws.project_dir / q), 480, 150)
    bg_only = _px(M.render_frame({**scene, "layers": scene["layers"][:1]}, 1.5, lambda q: ws.project_dir / q), 480, 150)
    assert sum(abs(a - b) for a, b in zip(top_bar, bg_only)) < 30


def test_matte_errors(call):
    bad = {"width": 320, "height": 180, "duration": 1, "layers": [
        {"type": "rect", "matte": {"layer": "nope"}}]}
    with pytest.raises(Exception) as e:
        M.render_frame(bad, 0, lambda p: p)
    assert "matte layer" in str(e.value)
    bad["layers"] = [{"name": "a", "type": "rect"}, {"type": "rect", "matte": {"layer": "a", "mode": "sideways"}}]
    with pytest.raises(Exception) as e:
        M.render_frame(bad, 0, lambda p: p)
    assert "luma" in str(e.value)
