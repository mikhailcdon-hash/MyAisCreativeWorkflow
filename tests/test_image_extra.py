import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import image_extra as X
from conftest import out_path


def _arr(p):
    return np.asarray(Image.open(p).convert("RGBA"), np.float32)


def test_selective_only_changes_inside_mask(call):
    r = call("image_edit", input="inputs/photo.jpg", format="png", operations=[
        {"op": "selective", "mask": {"kind": "rect", "x": 0, "y": 0, "width": "50%", "height": "100%"},
         "operations": [{"op": "filter", "name": "invert"}]}])
    out = _arr(out_path(r))
    orig = np.asarray(Image.open(out_path(r).parents[1] / "inputs" / "photo.jpg").convert("RGBA"), np.float32)
    left, right = np.abs(out - orig)[:, :550].mean(), np.abs(out - orig)[:, 650:].mean()
    assert left > 50 and right < 3


def test_selective_rejects_size_changing_ops(call):
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[
            {"op": "selective", "mask": {"kind": "alpha"}, "operations": [{"op": "crop", "aspect": "1:1"}]}])
    assert "size" in str(e.value)


@pytest.mark.parametrize("mask", [
    {"kind": "linear", "angle": 90, "start": 0.4, "end": 0.8},
    {"kind": "luminance", "low": 0.6, "high": 1.0},
    {"kind": "color", "color": [40, 70, 40], "tolerance": 0.1},
    {"kind": "image", "path": "inputs/logo.png"},
    [{"kind": "ellipse", "x": 10, "y": 10, "width": 100, "height": 100},
     {"kind": "rect", "x": 500, "y": 500, "width": 50, "height": 50, "invert": True}],
])
def test_mask_kinds_preview(call, mask):
    img = call("image_mask_preview", input="inputs/photo.jpg", mask=mask)
    assert img


def test_luminance_mask_selects_bright_sky_not_ground():
    im = Image.new("RGB", (100, 100), (250, 250, 250))
    im.paste((10, 10, 10), (0, 50, 100, 100))
    m = X.build_mask(im, X.Mask(kind="luminance", low=0.5, high=1.0))
    assert m[:40].mean() > 0.95 and m[60:].mean() < 0.05


def test_smart_crop_finds_the_detail():
    im = Image.new("RGB", (1000, 400), "white")
    for i in range(0, 200, 10):  # busy stripes on the far right
        im.paste((i, 0, 255 - i), (800 + i, 0, 805 + i, 400))
    out = X.smart_crop(im, X.SmartCrop(aspect="1:1"))
    assert out.size == (400, 400)
    assert np.asarray(out).std() > 30  # it kept the stripes, not plain white


def test_heal_fills_a_spot():
    im = Image.new("RGB", (200, 200), (100, 150, 200))
    im.paste((0, 0, 0), (90, 90, 110, 110))
    out = np.asarray(X.heal(im, X.Heal(regions=[X.Region(x=100, y=100, radius=14)], texture=0)).convert("RGB"), np.float32)
    assert np.abs(out[100, 100] - [100, 150, 200]).max() < 12


def test_perspective_corners_flatten_document(call):
    r = call("image_edit", input="inputs/photo.jpg", operations=[
        {"op": "perspective", "corners": [[100, 100], [900, 150], [950, 700], [80, 650]], "width": 600, "height": 400}])
    assert (r["info"]["width"], r["info"]["height"]) == (600, 400)
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "perspective", "corners": [[0, 0], [1, 1]]}])
    assert "4" in str(e.value)


def test_white_balance_removes_cast():
    im = Image.fromarray(np.full((50, 50, 3), (180, 140, 100), np.uint8))
    out = np.asarray(X.white_balance(im, X.WhiteBalance()).convert("RGB"), np.float32).reshape(-1, 3).mean(0)
    assert out.max() - out.min() < 4


def test_palette_and_export_sizes(call):
    r = call("image_palette", input="inputs/product.png", count=3)
    hexes = [c["hex"] for c in r["colors"]]
    assert any(h.startswith("#c") or h.startswith("#d") for h in hexes) and r["output"].endswith(".png")
    r = call("image_export_sizes", input="inputs/photo.jpg", sizes=["instagram_story", "youtube_thumbnail", "300x300"],
             method="fit_blur")
    sizes = sorted(Image.open(p).size for p in r["outputs"])
    assert sizes == [(300, 300), (1080, 1920), (1280, 720)]
    with pytest.raises(Exception):
        call("image_export_sizes", input="inputs/photo.jpg", sizes=["banana"])


def test_drop_shadow_and_outline_grow_canvas(call):
    cut = call("image_remove_background", input="inputs/product.png", method="corner_flood")
    r = call("image_edit", input=cut["output"], operations=[{"op": "trim"}, {"op": "outline", "width": 10},
                                                            {"op": "drop_shadow"}])
    assert r["info"]["width"] > 300


def test_watermark_image_and_bad_args(call):
    r = call("image_edit", input="inputs/photo.jpg", operations=[{"op": "watermark", "path": "inputs/logo.png"}])
    out_path(r)
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "watermark"}])
    assert "text or path" in str(e.value)
