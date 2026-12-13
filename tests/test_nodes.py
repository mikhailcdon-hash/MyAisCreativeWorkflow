"""Fusion-style node compositing: wiring by name, keys, mattes, transforms, still and video output."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit.core import find_tools


@pytest.fixture
def actor(ws):
    # a red square on a green screen
    im = Image.new("RGB", (320, 180), (0, 255, 0))
    im.paste((220, 20, 20), (120, 50, 200, 130))
    p = ws.project_dir / "inputs" / "actor.png"
    im.save(p)
    return "inputs/actor.png"


def test_key_and_merge_over_a_solid_still(call, actor):
    comp = {"width": 320, "height": 180, "nodes": {
        "bg": {"type": "color", "color": "#0000ff"},
        "actor": {"type": "media", "path": actor, "fit": "stretch"},
        "keyed": {"type": "effect", "input": "actor", "operations": [{"op": "chroma_key", "color": "#00ff00"}]},
        "comp": {"type": "merge", "background": "bg", "foreground": "keyed"}}, "output": "comp"}
    r = call("node_composite", comp=comp, output="comp.png")
    a = np.asarray(Image.open(r["output"]).convert("RGB"), int)
    assert a[90, 160, 0] > 180 and a[90, 160, 2] < 80   # the red square stays
    assert a[10, 10, 2] > 200 and a[10, 10, 1] < 60     # the green is gone, blue shows through


def test_one_node_feeds_two_branches_and_transform_moves(call, actor):
    comp = {"width": 320, "height": 180, "nodes": {
        "bg": {"type": "color", "color": "black"},
        "actor": {"type": "media", "path": actor, "fit": "stretch"},
        "keyed": {"type": "effect", "input": "actor", "operations": [{"op": "chroma_key", "color": "#00ff00"}]},
        "moved": {"type": "transform", "input": "keyed", "x": -100},
        "glow": {"type": "blur_matte", "input": "keyed", "radius": 6},
        "white": {"type": "color", "color": "white"},
        "glow_fill": {"type": "matte", "input": "white", "matte": "glow"},
        "a": {"type": "merge", "background": "bg", "foreground": "glow_fill", "opacity": 0.5},
        "comp": {"type": "merge", "background": "a", "foreground": "moved"}}, "output": "comp"}
    r = call("node_composite", comp=comp, output="branches.png")
    a = np.asarray(Image.open(r["output"]).convert("RGB"), int)
    assert a[90, 60, 0] > 180 and a[90, 60, 1] < 80     # square moved 100 px left
    g = a[90, 160]
    assert 90 < g[1] < 160 and abs(g[0] - g[2]) < 10     # the glow from the same key is still in place


def test_video_output_with_keyframed_transform_and_preview(call, actor, ws):
    comp = {"width": 320, "height": 180, "fps": 10, "duration": 1, "nodes": {
        "plate": {"type": "media", "path": "inputs/clip1.mp4"},
        "actor": {"type": "media", "path": actor, "fit": "stretch"},
        "keyed": {"type": "effect", "input": "actor", "operations": [{"op": "chroma_key", "color": "#00ff00"}]},
        "moved": {"type": "transform", "input": "keyed", "x": {"keyframes": [{"t": 0, "v": -100}, {"t": 1, "v": 100}]}},
        "comp": {"type": "merge", "background": "plate", "foreground": "moved"}}, "output": "comp"}
    r = call("node_composite", comp=comp, output="nodes.mp4")
    assert r["ok"]
    exe = find_tools().ffprobe
    n = subprocess.run([exe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", r["output"]], capture_output=True, text=True)
    assert int(n.stdout.strip()) == 10
    img = call("node_composite", comp=comp, preview_time=0.0, preview_node="moved")
    assert img[0].type == "image" and img[0].data


def test_bad_wiring_is_explained(call):
    with pytest.raises(Exception, match="loop back"):
        call("node_composite", comp={"nodes": {
            "a": {"type": "effect", "input": "b", "operations": []},
            "b": {"type": "effect", "input": "a", "operations": []}}, "output": "a"})
    with pytest.raises(Exception, match="isn't a node"):
        call("node_composite", comp={"nodes": {"a": {"type": "transform", "input": "nope"}}, "output": "a"})
    with pytest.raises(Exception, match="unknown type"):
        call("node_composite", comp={"nodes": {"a": {"type": "sparkle"}}})
