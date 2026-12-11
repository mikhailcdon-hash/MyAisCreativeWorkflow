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
