"""Automatic subject and sky selections."""
import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import smart_masks as SM
from conftest import out_path

W, H = 480, 320


def _landscape():
    rng = np.random.default_rng(1)
    y = np.linspace(0, 1, H)[:, None, None]
    img = np.concatenate([0.35 + 0.3 * y, 0.55 + 0.25 * y, 0.95 - 0.05 * y], -1) * np.ones((1, W, 1))
    hor = (0.55 * H + 15 * np.sin(np.linspace(0, 6, W))).astype(int)
    truth = np.zeros((H, W), bool)
    for x in range(W):
        img[hor[x]:, x] = [0.25, 0.45, 0.15]
        truth[: hor[x], x] = True
    ground = ~truth
    img[ground] += rng.normal(0, 0.08, (ground.sum(), 3))
    yy, xx = np.mgrid[0:H, 0:W]
    tree = ((xx - 350) ** 2 / 60 ** 2 + (yy - 115) ** 2 / 55 ** 2) < 1
    img[tree] = np.array([0.15, 0.35, 0.1]) + rng.normal(0, 0.07, (tree.sum(), 3))
    truth &= ~tree
    return np.clip(img, 0, 1), truth


def _product():
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.ones((H, W, 3)) * np.array([0.45, 0.5, 0.42]) + rng.normal(0, 0.04, (H, W, 3))
    img += np.linspace(-0.1, 0.1, W)[None, :, None]
    sub = ((xx - 210) ** 2 / 75 ** 2 + (yy - 170) ** 2 / 100 ** 2) < 1
    img[sub] = np.array([0.8, 0.25, 0.2]) + rng.normal(0, 0.05, (sub.sum(), 3))
    return np.clip(img, 0, 1), sub


def _iou(m, truth):
    s = m > 0.5
    return (s & truth).sum() / (s | truth).sum()


def _save(arr, path):
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


def test_sky_and_subject_masks_find_the_right_pixels():
    land, sky = _landscape()
    assert _iou(SM.sky_mask(land), sky) > 0.93
    prod, sub = _product()
    m = SM.subject_mask(prod, method="saliency")
    assert _iou(m, sub) > 0.93
    info = SM.describe_mask(m)
    assert 10 < info["selected_percent"] < 25 and abs(info["centre_percent"][0] - 43.75) < 3
    # no sky in a picture without one; nothing jumps out of a flat picture
    assert (SM.sky_mask(np.full((H, W, 3), [0.3, 0.5, 0.2])) > 0.5).mean() < 0.01
    assert (SM.subject_mask(np.full((H, W, 3), 0.5), method="saliency") > 0.5).mean() < 0.05


def test_guided_filter_follows_edges():
    g = np.zeros((40, 40), np.float32)
    g[:, 20:] = 1
    rough = (g + np.random.default_rng(0).normal(0, 0.3, g.shape)).astype(np.float32)
    out = SM.guided_filter(g, rough, 3, 1e-3)
    assert np.abs(out - g).mean() < np.abs(rough - g).mean() * 0.4


def test_sky_and_subject_in_tools(call, ws):
    land, sky = _landscape()
    _save(land, ws.project_dir / "inputs" / "land.png")
    prod, sub = _product()
    _save(prod, ws.project_dir / "inputs" / "product.png")
    # darken only the sky
    out = out_path(call("image_edit", input="inputs/land.png", format="png", operations=[
        {"op": "selective", "mask": {"kind": "sky"}, "operations": [{"op": "adjust", "exposure": -1}]}]))
    a = np.asarray(Image.open(out).convert("RGB"), np.float32)
    before = land * 255
    assert a[sky].mean() < before[sky].mean() - 25
    assert abs(a[~sky & (np.arange(H)[:, None] > H * 0.75)].mean() - before[~sky & (np.arange(H)[:, None] > H * 0.75)].mean()) < 3
    # cut the subject out
    cut = out_path(call("image_edit", input="inputs/product.png", format="png",
                        operations=[{"op": "mask_to_alpha", "mask": {"kind": "subject", "method": "saliency"}}]))
    alpha = np.asarray(Image.open(cut).getchannel("A"), np.float32) / 255
    assert _iou(alpha, sub) > 0.9
    # inverted subject = background, preview works
    prev = call("image_mask_preview", input="inputs/product.png", mask={"kind": "subject", "invert": True})
    assert prev
    # in a colour-page node on video
    clip = ws.project_dir / "inputs" / "land.mp4"
    from conftest import ff
    ff("-loop", "1", "-i", str(ws.project_dir / "inputs" / "land.png"), "-t", "1", "-r", "10",
       "-pix_fmt", "yuv420p", str(clip))
    r = call("video_grade", input="inputs/land.mp4", nodes=[
        {"name": "sky", "operations": [{"op": "adjust", "saturation": 0.5}], "window": {"kind": "sky"}}])
    assert r["info"]["duration"] > 0.5


def test_mask_errors(call, ws):
    prod, _ = _product()
    _save(prod, ws.project_dir / "inputs" / "product.png")
    with pytest.raises(Exception, match="model"):
        call("image_edit", input="inputs/product.png",
             operations=[{"op": "mask_to_alpha", "mask": {"kind": "subject", "method": "model"}}])
    with pytest.raises(Exception, match="not found|No such|exist"):
        call("image_edit", input="inputs/product.png",
             operations=[{"op": "mask_to_alpha", "mask": {"kind": "subject", "model": "inputs/nope.onnx"}}])
    with pytest.raises(Exception, match="sensitivity"):
        call("image_edit", input="inputs/product.png",
             operations=[{"op": "selective", "mask": {"kind": "sky", "sensitivity": 3}, "operations": []}])


def _bricks():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:240, 0:320]
    img = np.zeros((240, 320, 3), np.float32)
    img[:] = [0.6, 0.3, 0.2]
    mortar = ((yy % 20) < 3) | (((xx + 10 * ((yy // 20) % 2)) % 40) < 3)
    img[mortar] = [0.85, 0.85, 0.8]
    img += rng.normal(0, 0.03, img.shape)
    img[:70] = [0.4, 0.6, 0.95]
    return np.clip(img, 0, 1).astype(np.float32)


def test_content_aware_fill_rebuilds_texture(call, ws):
    from ai_media_toolkit import inpaint as IP

    img = _bricks()
    hole = np.zeros(img.shape[:2], bool)
    hole[50:130, 120:200] = True
    out = IP.fill_region(img * ~hole[..., None], hole, quality="fast")
    assert np.abs(out[hole] - img[hole]).mean() < 0.06  # close to what was really there
    assert out[hole].std(0).mean() > img[hole].std(0).mean() * 0.8  # real texture, not a smooth smear
    assert np.array_equal(out[~hole], (img * ~hole[..., None])[~hole])  # the rest is untouched
    # through the tool: a red ball painted on the wall disappears
    pic = img.copy()
    yy, xx = np.mgrid[0:240, 0:320]
    ball = (xx - 200) ** 2 + (yy - 160) ** 2 < 30 ** 2
    pic[ball] = [0.1, 0.1, 0.9]
    _save(pic, ws.project_dir / "inputs" / "wall.png")
    r = call("image_edit", input="inputs/wall.png", format="png", operations=[
        {"op": "content_aware_fill", "mask": {"kind": "color", "color": "#1a1ae6", "tolerance": 0.15}, "grow": 3}])
    a = np.asarray(Image.open(out_path(r)).convert("RGB"), np.float32) / 255
    assert a[ball][:, 2].mean() < 0.4  # no blue left
    assert np.abs(a[ball] - img[ball]).mean() < 0.08
    with pytest.raises(Exception, match="regions"):
        call("image_edit", input="inputs/wall.png", operations=[{"op": "content_aware_fill"}])
    with pytest.raises(Exception, match="whole picture"):
        call("image_edit", input="inputs/wall.png",
             operations=[{"op": "content_aware_fill", "regions": [{"x": 0, "y": 0, "width": "100%", "height": "100%"}]}])
