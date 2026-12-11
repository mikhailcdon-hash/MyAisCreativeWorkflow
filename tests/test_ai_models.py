"""AI subject models: download with checksum, offline fallback, and (when a model is already on disk) real runs.

Set AI_MEDIA_TEST_MODEL_DIR to a folder holding the model files to run the real-model tests; they are skipped
otherwise, so the test suite never downloads anything.
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ai_media_toolkit import ai_models as AI
from ai_media_toolkit import smart_masks as SM
from ai_media_toolkit.core import MediaError

REAL = os.environ.get("AI_MEDIA_TEST_MODEL_DIR")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _fake_spec(data: bytes, good: bool = True) -> AI.ModelSpec:
    digest = hashlib.sha256(data if good else b"other").hexdigest()
    return replace(AI.MODELS["fast"], file="tiny-test.onnx", sha256=digest, size=len(data))


def test_download_verifies_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_MEDIA_MODEL_DIR", str(tmp_path))
    data = os.urandom(3000)
    seen = []
    s = _fake_spec(data)
    p = AI.download(s, opener=lambda req, timeout: _Resp(data), progress=lambda a, b: seen.append(a))
    assert p.read_bytes() == data and p.parent == tmp_path and seen[-1] == 3000
    assert AI.is_cached(s)
    # second call uses the cache, no network
    assert AI.download(s, opener=lambda *a, **k: pytest.fail("downloaded twice")) == p

    bad = replace(_fake_spec(data, good=False), file="bad.onnx")
    with pytest.raises(MediaError, match="checksum"):
        AI.download(bad, opener=lambda req, timeout: _Resp(data))
    assert not (tmp_path / "bad.onnx").exists() and not list(tmp_path.glob("*.part"))

    def boom(req, timeout):
        raise OSError("no network")

    with pytest.raises(MediaError, match="Could not download"):
        AI.download(replace(s, file="other.onnx"), opener=boom)


def test_specs_licences_and_names():
    assert {AI.spec(n).name for n in ("fast", "u2netp", "standard", "isnet", "best", "BiRefNet")} == {"fast", "standard", "best"}
    for s in AI.MODELS.values():
        assert s.url.startswith("https://github.com/danielgatis/rembg/releases/download/")
        assert s.licence in ("Apache-2.0", "MIT") and len(s.sha256) == 64
    with pytest.raises(MediaError, match="Unknown model"):
        AI.spec("huge")
    st = AI.status()
    assert st["downloads_allowed"] is False and not any(m["downloaded"] for m in st["models"])


def _person():
    img = Image.new("RGB", (320, 240), (90, 140, 200))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 170, 320, 240), fill=(70, 120, 60))
    d.ellipse((140, 40, 180, 85), fill=(230, 190, 160))
    d.rectangle((130, 85, 190, 200), fill=(200, 40, 50))
    return np.asarray(img, np.float32) / 255


def test_auto_falls_back_without_a_model():
    m, used = SM.subject_mask_ex(_person())
    assert used.startswith("built-in") and m.shape == (240, 320)
    with pytest.raises(MediaError, match="downloads are switched off"):
        SM.subject_mask_ex(_person(), method="ai")
    with pytest.raises(MediaError, match="subject method"):
        SM.subject_mask_ex(_person(), method="magic")


def test_tools_report_models(call, ws):
    st = call("ai_models")
    assert [m["name"] for m in st["models"]] == ["fast", "standard", "best"]
    doc = call("doctor")
    assert doc["ai_models"]["downloaded"] == [] and doc["ai_models"]["downloads_allowed"] is False
    with pytest.raises(Exception, match="action"):
        call("ai_models", action="explode")
    # background removal still works offline (falls back to corner flood)
    Image.fromarray((_person() * 255).astype(np.uint8)).save(ws.project_dir / "inputs" / "p.png")
    r = call("image_remove_background", input="inputs/p.png")
    assert Path(r["output"]).exists()
    with pytest.raises(Exception, match="switched off"):
        call("image_remove_background", input="inputs/p.png", method="ai")


@pytest.mark.skipif(not REAL, reason="set AI_MEDIA_TEST_MODEL_DIR to run real model tests")
@pytest.mark.parametrize("name", ["fast", "standard"])
def test_real_model_finds_the_subject(name, monkeypatch):
    monkeypatch.setenv("AI_MEDIA_MODEL_DIR", REAL)
    if not AI.is_cached(AI.spec(name)):
        pytest.skip(f"{name} model not in {REAL}")
    rgb = _person()
    m, used = SM.subject_mask_ex(rgb, method="auto", model=name)
    assert name in used
    figure = np.zeros((240, 320), bool)
    figure[45:200, 135:185] = True
    assert m[figure].mean() > 0.6 and m[~figure].mean() < 0.15


@pytest.mark.skipif(not REAL, reason="set AI_MEDIA_TEST_MODEL_DIR to run real model tests")
def test_real_model_in_tools(call, ws, monkeypatch):
    monkeypatch.setenv("AI_MEDIA_MODEL_DIR", REAL)
    if not AI.is_cached(AI.spec("fast")):
        pytest.skip("fast model not present")
    Image.fromarray((_person() * 255).astype(np.uint8)).save(ws.project_dir / "inputs" / "p.png")
    r = call("image_remove_background", input="inputs/p.png", method="ai", model="fast")
    with Image.open(r["output"]) as im:
        a = np.asarray(im.getchannel("A"))
    assert a[120, 160] > 200 and a[10, 10] < 40
    call("image_edit", input="inputs/p.png",
         operations=[{"op": "mask_to_alpha", "mask": {"kind": "subject", "method": "ai", "model": "fast"}}])


class _FakeInpaint:
    """Stands in for an ONNX inpainting model: fills with flat green, in 0-255 like some LaMa exports."""

    class _In:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def __init__(self, shape):
        self.shape = shape
        self.seen = None

    def get_inputs(self):
        return [self._In("image", self.shape), self._In("mask", [1, 1] + self.shape[2:])]

    def run(self, _names, feeds):
        x, m = feeds["image"], feeds["mask"]
        self.seen = x.shape
        assert x[0, :, m[0, 0] > 0.5].max() == 0  # the hole is blanked before the model sees it
        y = np.zeros_like(x)
        y[:, 1] = 255.0
        return [y]


@pytest.mark.parametrize("shape", [[1, 3, 512, 512], [1, 3, "h", "w"]])
def test_inpaint_model_hook(call, ws, monkeypatch, shape):
    from ai_media_toolkit import ai_models as AI

    fake = _FakeInpaint(shape)
    model = ws.project_dir / "inputs" / "fake_lama.onnx"
    model.write_bytes(b"stand-in")
    monkeypatch.setattr(AI, "session", lambda path: fake)
    r = call("image_edit", input="inputs/photo.jpg", output="filled_ai.png", operations=[
        {"op": "content_aware_fill", "regions": [{"x": 820, "y": 170, "width": 110, "height": 110}],
         "grow": 0, "model": "inputs/fake_lama.onnx"}])
    from PIL import Image

    out = np.asarray(Image.open(r["output"]).convert("RGB"), np.int32)
    src = np.asarray(Image.open(ws.project_dir / "inputs" / "photo.jpg").convert("RGB"), np.int32)
    assert tuple(out[225, 875]) == (0, 255, 0)  # filled by the model
    assert np.abs(out[600:, :200] - src[600:, :200]).max() <= 2  # the rest untouched
    if shape[2] == 512:
        assert fake.seen == (1, 3, 512, 512)
    else:
        assert fake.seen[2] % 8 == 0 and fake.seen[3] % 8 == 0
    with pytest.raises(Exception, match="wasn't found"):
        call("image_edit", input="inputs/photo.jpg", operations=[
            {"op": "content_aware_fill", "regions": [{"x": 10, "y": 10, "width": 20, "height": 20}],
             "model": "/nowhere/lama.onnx"}])
