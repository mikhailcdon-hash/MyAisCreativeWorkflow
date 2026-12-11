import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import image_ops as I
from ai_media_toolkit import lut_tools as L
from conftest import out_path


def _mean_rgb(path, frame_png=None):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32).reshape(-1, 3).mean(0)


def test_identity_cube_round_trip(tmp_path):
    lut = L.identity_grid(9)
    p = L.write_cube(lut, tmp_path / "id.cube")
    back = I._load_cube(p)
    assert np.allclose(back, lut, atol=1e-5)
    rgb = np.random.default_rng(0).random((4, 5, 3)).astype(np.float32)
    assert np.allclose(I.apply_lut_array(rgb, back), rgb, atol=1e-4)


def test_lut_from_ops_matches_the_photo_edit(call, ws):
    ops = [{"op": "adjust", "contrast": 0.2, "saturation": -0.3, "temperature": 0.2}]
    r = call("lut_create", operations=ops, size=33)
    cube = out_path(r)
    assert cube.suffix == ".cube"
    direct = out_path(call("image_edit", input="inputs/photo.jpg", operations=ops, format="png"))
    via = out_path(call("image_edit", input="inputs/photo.jpg", operations=[{"op": "lut", "path": str(cube)}],
                        format="png"))
    a = np.asarray(Image.open(direct).convert("RGB"), np.float32)
    b = np.asarray(Image.open(via).convert("RGB"), np.float32)
    assert np.abs(a - b).mean() < 2.0


@pytest.mark.parametrize("op", [{"op": "blur", "radius": 3}, {"op": "vignette"}, {"op": "resize", "width": 10}])
def test_lut_refuses_spatial_ops(call, op):
    with pytest.raises(Exception, match="LUT"):
        call("lut_create", operations=[op], size=9)


def test_lut_from_example_learns_the_grade(call, ws):
    ops = [{"op": "adjust", "contrast": 0.15, "temperature": 0.3}]
    graded = out_path(call("image_edit", input="inputs/photo.jpg", operations=ops, format="png"))
    cube = out_path(call("lut_from_example", before="inputs/photo.jpg", after=str(graded)))
    again = out_path(call("image_edit", input="inputs/photo.jpg", operations=[{"op": "lut", "path": str(cube)}],
                          format="png"))
    a = np.asarray(Image.open(graded).convert("RGB"), np.float32)
    b = np.asarray(Image.open(again).convert("RGB"), np.float32)
    assert np.abs(a - b).mean() < 4.0


def test_color_match_photo_moves_towards_reference(call, ws):
    ref = ws.project_dir / "inputs" / "warm_ref.png"
    Image.new("RGB", (64, 64), (230, 140, 60)).save(ref)
    src = "inputs/photo.jpg"
    before = _mean_rgb(ws.project_dir / src)
    r = call("color_match", input=src, reference="inputs/warm_ref.png", strength=1.0, save_lut=True)
    assert len(r["outputs"]) == 2 and r["outputs"][1].endswith(".cube")
    after = _mean_rgb(ws.project_dir / r["outputs"][0])
    target = np.array([230, 140, 60], np.float32)
    assert np.abs(after - target).sum() < np.abs(before - target).sum() * 0.5


def test_color_match_video_and_color_ops(call, ws):
    r = call("color_match", input="inputs/clip1.mp4", reference="inputs/warm_ref.png", strength=0.9)
    assert r["info"]["duration"] > 1
    frame = out_path(call("video_extract_frames", input=str(out_path(r)), count=1))
    m = _mean_rgb(frame)
    assert m[0] > m[2]  # warmer: more red than blue
    r2 = call("video_edit", input="inputs/clip1.mp4",
              operations=[{"op": "color_ops", "operations": [{"op": "adjust", "saturation": -1}]}])
    gray = out_path(call("video_extract_frames", input=str(out_path(r2)), count=1))
    px = np.asarray(Image.open(gray).convert("RGB"), np.float32)
    assert np.abs(px[..., 0] - px[..., 2]).mean() < 6  # black and white


def test_lut_and_reframe_with_awkward_file_names(call, tmp_path):
    """Apostrophes, colons, brackets and emoji in paths used inside ffmpeg filters."""
    import shutil
    folder = tmp_path / "Mik's stuff: v2"
    folder.mkdir()
    r = call("lut_create", operations=[{"op": "adjust", "contrast": 0.2}], output="plain.cube")
    lut = folder / "Mik's look: warm [1] 😀.cube"
    shutil.copy(r["output"], lut)
    clip = folder / "day 1: Mik's [final].mp4"
    shutil.copy(call("media_probe", path="inputs/clip1.mp4")["path"], clip)
    r = call("video_edit", input=str(clip), end=1.0, operations=[{"op": "lut", "path": str(lut)}])
    assert r["info"]["duration"] > 0.5


def _log_chart(path, cv_grey):
    """A flat 'log' test chart: a grey ramp around the profile's mid-grey code value plus a saturated patch."""
    ramp = np.linspace(0.1, 0.75, 64, dtype=np.float32)
    arr = np.tile(ramp[None, :, None], (48, 1, 3))
    arr[:16, :16] = cv_grey
    arr[32:, 48:] = [cv_grey + 0.08, cv_grey, cv_grey - 0.05]
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


@pytest.mark.parametrize("profile,cv", [("slog3", 0.411), ("sony", 0.411), ("logc3", 0.391), ("vlog", 0.423),
                                        ("clog3", 0.343), ("apple_log", 0.488), ("dlog", 0.399)])
def test_color_space_log_to_rec709(call, ws, profile, cv):
    src = ws.project_dir / "inputs" / "log_chart.png"
    _log_chart(src, cv)
    out = out_path(call("image_edit", input="inputs/log_chart.png",
                        operations=[{"op": "color_space", "profile": profile}], format="png"))
    a = np.asarray(Image.open(src).convert("RGB"), np.float32)
    b = np.asarray(Image.open(out).convert("RGB"), np.float32)
    grey = b[:16, :16].mean((0, 1))
    assert np.all(np.abs(grey - 116) < 12), grey  # 18% grey lands at normal video mid-grey
    assert np.abs(grey[0] - grey[2]) < 4  # and stays neutral
    assert b[:, :, 0].std() > a[:, :, 0].std() * 1.3  # flat log picture gets its contrast back
    warm = b[36:, 52:].mean((0, 1))
    assert warm[0] > warm[2] + 20  # colour comes back too (gamut is widened out of log)


def test_color_space_options_errors_and_lut_export(call, ws):
    _log_chart(ws.project_dir / "inputs" / "log_chart.png", 0.411)
    base = {"op": "color_space", "profile": "slog3"}
    outs = {}
    for name, extra in [("plain", {}), ("bright", {"exposure": 1}), ("mono", {"saturation": 0}),
                        ("half", {"strength": 0.5}), ("clip", {"tone_map": "none"}), ("lum", {"tone_map": "luminance"})]:
        p = out_path(call("image_edit", input="inputs/log_chart.png", operations=[{**base, **extra}], format="png"))
        outs[name] = np.asarray(Image.open(p).convert("RGB"), np.float32)
    assert outs["bright"].mean() > outs["plain"].mean() + 15
    assert np.abs(outs["mono"][..., 0] - outs["mono"][..., 2]).max() < 3
    src = np.asarray(Image.open(ws.project_dir / "inputs" / "log_chart.png").convert("RGB"), np.float32)
    assert np.abs(outs["half"] - (src + outs["plain"]) / 2).mean() < 3
    for bad, msg in [({"profile": "red_log"}, "slog3"), ({"tone_map": "hard"}, "tone_map"),
                     ({"exposure": 9}, "stops"), ({"saturation": 5}, "saturation")]:
        with pytest.raises(Exception, match=msg):
            call("image_edit", input="inputs/log_chart.png", operations=[{**base, **bad}])
    cube = out_path(call("lut_create", operations=[{"op": "color_space", "profile": "logc3"}], size=33))
    via = out_path(call("image_edit", input="inputs/log_chart.png", operations=[{"op": "lut", "path": str(cube)}],
                        format="png"))
    direct = out_path(call("image_edit", input="inputs/log_chart.png",
                           operations=[{"op": "color_space", "profile": "logc3"}], format="png"))
    assert np.abs(np.asarray(Image.open(via), np.float32) - np.asarray(Image.open(direct), np.float32)).mean() < 2


def test_color_space_on_video_and_in_grade(call, ws):
    r = call("video_edit", input="inputs/clip1.mp4", operations=[{"op": "color_space", "profile": "vlog"}])
    assert r["info"]["duration"] > 1
    r2 = call("video_grade", input="inputs/clip1.mp4", end=1,
              nodes=[{"name": "cst", "operations": [{"op": "color_space", "profile": "vlog"}]},
                     {"name": "look", "operations": [{"op": "adjust", "saturation": 0.2}]}])
    assert r2["info"]["duration"] > 0.5
