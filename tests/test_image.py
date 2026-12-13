import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import image_ops as I
from conftest import out_path

# one representative call for every image operation
OPS = {
    "crop": {"aspect": "1:1"},
    "resize": {"width": 300},
    "rotate": {"degrees": 15},
    "flip": {"direction": "both"},
    "pad": {"all": 20, "color": "white"},
    "round_corners": {"radius": 60},
    "adjust": {"exposure": 0.5, "contrast": 0.3, "saturation": 0.2, "vibrance": 0.2, "temperature": 0.3,
               "tint": -0.1, "hue_shift": 20, "highlights": -0.3, "shadows": 0.3, "clarity": 0.3, "gamma": 1.1},
    "levels": {"black_point": 20, "white_point": 230, "gamma": 1.2},
    "curves": {"rgb": [[0, 0], [64, 48], [192, 210], [255, 255]], "blue": [[0, 20], [255, 235]]},
    "auto_enhance": {"equalize": True},
    "color_balance": {"shadows": [-0.1, 0.05, 0.15], "highlights": [0.15, 0.05, -0.1]},
    "filter": {"name": "teal_orange"},
    "lut": {"path": "inputs/warm.cube", "strength": 0.8},
    "blur": {"kind": "tilt_shift", "radius": 6},
    "sharpen": {"amount": 1.5},
    "denoise": {"size": 5},
    "vignette": {"strength": 0.6},
    "grain": {"amount": 0.2, "seed": 1},
    "pixelate": {"block_size": 16, "region": [100, 100, 200, 200]},
    "stylize": {"name": "sketch"},
    "chroma_key": {"color": "#00ff00"},
    "opacity": {"value": 0.5},
    "text": {"text": "Hello\nWorld", "size": 72, "anchor": "bottom", "shadow": True, "stroke_width": 3,
             "background": [0, 0, 0, 120]},
    "shape": {"kind": "arrow", "box": [50, 50, 400, 300], "width": 8, "outline": "yellow"},
    "gradient": {"colors": ["#00000000", "#000000cc"]},
    "overlay": {"path": "inputs/logo.png", "anchor": "top_right", "width_percent": 20, "opacity": 0.8, "blend_mode": "screen"},
    "remove_background": {"method": "corner_flood"},
    "trim": {"padding": 4},
    # masks, colour, geometry, retouching, effects
    "selective": {"mask": {"kind": "radial", "cx": "70%", "cy": "30%", "radius": "25%", "feather": 10},
                  "operations": [{"op": "adjust", "exposure": 1.0}, {"op": "sharpen"}]},
    "mask_to_alpha": {"mask": {"kind": "ellipse", "x": "10%", "y": "10%", "width": "80%", "height": "80%"}},
    "hsl": {"blues": {"saturation": 0.6, "lightness": -0.3}, "oranges": {"hue": 20}},
    "split_tone": {"amount": 0.6},
    "gradient_map": {"colors": ["#1b0033", "#ff2e88", "#ffe7a3"]},
    "channel_mixer": {"red": [0.4, 0.5, 0.1], "monochrome": True},
    "replace_color": {"source": [40, 70, 40], "target": "#3060ff", "tolerance": 0.2},
    "color_match": {"path": "inputs/portrait.jpg", "strength": 0.7},
    "white_balance": {"method": "gray_world"},
    "dehaze": {"amount": 0.6},
    "perspective": {"keystone_y": 0.3},
    "lens": {"distortion": -0.2, "chromatic_aberration": 6, "zoom": 1.05},
    "mirror": {"mode": "quad"},
    "smart_crop": {"aspect": "9:16"},
    "fit_blur": {"aspect": "9:16"},
    "redact": {"regions": [{"x": 800, "y": 150, "width": 150, "height": 150}], "style": "pixelate"},
    "heal": {"regions": [{"x": 875, "y": 225, "radius": 80}]},
    "glitch": {"amount": 0.7, "seed": 3},
    "drop_shadow": {"offset": [10, 10], "blur": 8},
    "outline": {"width": 6, "color": "yellow"},
    "watermark": {"text": "SAMPLE", "tile": True, "opacity": 0.4},
    "border": {"width": 30, "bottom_extra": 90, "color": "white"},
    "threshold": {"adaptive": True},
    "bloom": {"threshold": 0.6, "amount": 1.2},
    "halftone": {"cell": 8},
    "color_space": {"profile": "slog3", "exposure": -0.5},
    "aces_transform": {"input": "rec709", "output": "acescct"},
    "content_aware_fill": {"regions": [{"x": 875, "y": 225, "radius": 40}], "quality": "fast"},
}


def test_every_image_op_is_covered():
    assert set(OPS) == set(I.IMAGE_OPS), set(I.IMAGE_OPS) ^ set(OPS)


@pytest.mark.parametrize("name", sorted(OPS))
def test_image_op(call, name):
    r = call("image_edit", input="inputs/photo.jpg", operations=[{"op": name, **OPS[name]}], format="png")
    p = out_path(r)
    im = Image.open(p)
    assert im.width > 0 and im.height > 0
    original = Image.open(p.parents[1] / "inputs" / "photo.jpg").convert("RGBA").resize(im.size)
    if name not in ("trim",):
        diff = np.abs(np.asarray(im.convert("RGBA"), np.int16) - np.asarray(original, np.int16)).mean()
        assert diff > 0.01, f"{name} did not change the image"


def test_crop_and_resize_sizes(call):
    r = call("image_edit", input="inputs/photo.jpg", operations=[{"op": "crop", "aspect": "4:5"}, {"op": "resize", "width": 400}])
    assert r["info"]["width"] == 400 and r["info"]["height"] == 500
    r = call("image_edit", input="inputs/photo.jpg", operations=[{"op": "resize", "width": 500, "height": 500, "mode": "fill"}])
    assert (r["info"]["width"], r["info"]["height"]) == (500, 500)


def test_input_is_never_modified(call, ws):
    src = ws.project_dir / "inputs" / "photo.jpg"
    before = src.read_bytes()
    call("image_edit", input="inputs/photo.jpg", operations=[{"op": "filter", "name": "invert"}], output="inv.jpg")
    r = call("image_edit", input="inputs/photo.jpg", operations=[{"op": "filter", "name": "invert"}], output="inv.jpg")
    assert src.read_bytes() == before
    assert r["output"].endswith("inv-2.jpg")  # never overwrites earlier outputs


def test_bad_op_gives_helpful_error(call):
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "sparkle"}])
    assert "Available" in str(e.value)
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "crop", "x": 5000, "y": 0, "width": 10}])
    assert "outside" in str(e.value)


def test_background_removal_makes_transparency(call):
    r = call("image_remove_background", input="inputs/product.png", method="corner_flood")
    im = Image.open(out_path(r))
    assert im.mode == "RGBA"
    a = np.asarray(im.getchannel("A"))
    assert a[5, 5] < 10 and a[300, 300] > 245


def test_image_create_and_composite_grid(call):
    r = call("image_create", width=1080, height=1350, gradient=["#141e30", "#243b55"],
             operations=[{"op": "text", "text": "SALE", "size": 200, "bold": True, "anchor": "center"},
                         {"op": "overlay", "path": "inputs/logo.png", "anchor": "bottom", "width": 300}],
             output="poster.png")
    assert r["info"]["width"] == 1080
    r = call("image_composite", layers=[{"path": "inputs/photo.jpg"},
                                        {"path": "inputs/product.png", "width": 300, "anchor": "bottom_left", "margin": 20,
                                         "operations": [{"op": "remove_background", "method": "corner_flood"}]},
                                        {"path": "inputs/logo.png", "x": 10, "y": 10, "blend_mode": "multiply", "opacity": 0.7}])
    assert r["info"]["width"] == 1200
    r = call("image_grid", inputs=["inputs/photo.jpg", "inputs/product.png", "inputs/portrait.jpg"], columns=2, labels=True)
    out_path(r)


def test_batch_convert_analyze_compare(call):
    r = call("image_batch", inputs=["inputs/*.jpg"], operations=[{"op": "resize", "width": 200}], format="webp",
             output_folder="thumbs")
    assert r["count"] == 2 and not r["errors"]
    r = call("image_convert", input="inputs/photo.jpg", format="webp", quality=70, max_size=600)
    assert r["info"]["width"] == 600
    a = call("image_analyze", input="inputs/photo.jpg")
    assert 0 < a["mean_brightness"] < 1 and len(a["dominant_colors"]) >= 3
    c = call("image_compare", a="inputs/photo.jpg", b=r["output"])
    assert c["psnr_db"] > 20


def test_text_fits_inside_narrow_image(call, ws):
    from PIL import Image
    from ai_media_toolkit.image_ops import Text, text
    im = Image.new("RGB", (300, 200), "black")
    out = text(im, Text(text="A VERY LONG HEADLINE THAT WOULD OVERFLOW", size=90, margin=10))
    arr = __import__("numpy").asarray(out.convert("L"))
    # left/right 3-pixel columns stay empty => text was shrunk to fit
    assert arr[:, :3].max() == 0 and arr[:, -3:].max() == 0
    assert arr.max() > 200


def test_heic_photos(call, tmp_path, monkeypatch):
    """iPhone HEIC photos: clear message where they can't open, and macOS's sips converter is used on a Mac."""
    import shutil
    import stat
    import sys as _sys

    from PIL import Image as _Image

    from ai_media_toolkit import core

    heic = tmp_path / "IMG_0001.HEIC"
    heic.write_bytes(b"not really heic")
    monkeypatch.setitem(_sys.modules, "pillow_heif", None)  # behave as if the library isn't installed
    monkeypatch.setattr(core.sys, "platform", "linux")
    with pytest.raises(Exception) as e:
        call("image_edit", input=str(heic), operations=[{"op": "adjust", "brightness": 0.1}])
    assert "HEIC photo" in str(e.value)

    # A stand-in for macOS's sips: writes a real PNG where sips would.
    real = tmp_path / "decoded.png"
    _Image.new("RGB", (40, 30), (200, 120, 50)).save(real)
    fake = tmp_path / "sips"
    fake.write_text(f"#!/bin/sh\n# args: -s format png SRC --out DEST\ncp {real} \"$6\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(core.sys, "platform", "darwin")
    real_which = shutil.which
    monkeypatch.setattr(core.shutil, "which", lambda n: str(fake) if n == "sips" else real_which(n))
    info = call("media_probe", path=str(heic))
    assert (info["width"], info["height"]) == (40, 30)
    r = call("image_edit", input=str(heic), operations=[{"op": "adjust", "brightness": 0.1}])
    assert r["output"].endswith(".jpg") and r["info"]["width"] == 40


def test_camera_raw_photos(call, ws, tmp_path, monkeypatch):
    """Camera RAW: developed through whatever decoder is present (a dcraw stand-in here), cached, read-only,
    and edits come out as JPG, including in batches; with no decoder the message says what to do."""
    import shutil
    import stat
    import sys as _sys

    from PIL import Image as _Image

    from ai_media_toolkit import core

    inputs = ws.project_dir / "inputs"
    raw = inputs / "DSC_0042.NEF"
    raw.write_bytes(b"pretend raw sensor data")
    monkeypatch.setitem(_sys.modules, "rawpy", None)  # behave as if rawpy isn't installed
    monkeypatch.setattr(core.sys, "platform", "linux")
    real_which = shutil.which
    monkeypatch.setattr(core.shutil, "which", lambda n: None if n in ("dcraw", "dcraw_emu", "sips") else real_which(n))
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/DSC_0042.NEF", operations=[{"op": "adjust", "exposure": 0.3}])
    assert "camera RAW" in str(e.value) and "rawpy" in str(e.value)

    # A stand-in for dcraw: prints a developed TIFF to stdout, as `dcraw -w -T -c` does.
    dev = tmp_path / "developed.tif"
    _Image.new("RGB", (60, 40), (90, 140, 200)).save(dev)
    fake = tmp_path / "dcraw"
    fake.write_text(f"#!/bin/sh\ncat {dev}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(core.shutil, "which", lambda n: str(fake) if n == "dcraw" else (None if n in ("dcraw_emu", "sips") else real_which(n)))
    info = call("media_probe", path="inputs/DSC_0042.NEF")
    assert (info["width"], info["height"]) == (60, 40)
    r = call("image_edit", input="inputs/DSC_0042.NEF", operations=[{"op": "white_balance", "method": "gray_world"}])
    assert r["output"].endswith(".jpg")
    fake.unlink()  # the developed copy is cached, so later calls don't need the decoder again
    r = call("image_batch", inputs=["inputs/*.NEF"], operations=[{"op": "resize", "width": 30}], output_folder="raws")
    assert (r.get("outputs") or [r.get("output")])[0].endswith(".jpg"), r
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/DSC_0042.NEF", operations=[], output="back.nef")
    assert "read-only" in str(e.value)
    raw.unlink()
