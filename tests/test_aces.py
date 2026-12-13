"""ACES colour management: correct matrices and curves, round trips, and the op on photos and video."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit import colorspace as C


def test_matrices_and_curves_match_the_aces_spec():
    # AP1 -> Rec.709 and AP0 -> AP1 as published by the Academy (to 3 decimals)
    assert np.allclose(C.gamut_matrix("ap1", "rec709"),
                       [[1.7051, -0.6218, -0.0833], [-0.1303, 1.1408, -0.0105], [-0.0240, -0.1290, 1.1530]], atol=2e-3)
    assert np.allclose(C.gamut_matrix("ap0", "ap1"),
                       [[1.4514, -0.2365, -0.2149], [-0.0766, 1.1762, -0.0997], [0.0083, -0.0060, 0.9977]], atol=2e-3)
    x = np.array([0.0005, 0.18, 1.0, 40.0])
    assert np.allclose(C._acescct(C.acescct_encode(x)), x, rtol=1e-6)
    assert np.allclose(C._acescc(C.acescc_encode(x)), x, rtol=1e-6)
    assert C.acescct_encode(0.18) == pytest.approx(0.4135, abs=1e-3)  # mid grey in ACEScct
    # the output transform: mid grey to about 10% display light, white stays neutral, highlights roll off
    d = C.aces_odt(np.array([[0.18, 0.18, 0.18], [8.0, 8.0, 8.0]]))
    assert d[0, 0] == pytest.approx(0.105, abs=0.01) and np.ptp(d[0]) < 1e-3
    assert 0.9 < d[1, 0] <= 1.0
    assert np.allclose(C.aces_odt(C.aces_odt_inverse(np.array([0.05, 0.3, 0.7]))), [0.05, 0.3, 0.7], atol=2e-3)


def test_rec709_round_trip_and_log_to_aces(call, ws):
    r = call("image_edit", input="inputs/photo.jpg", output="aces_rt.png", operations=[
        {"op": "aces_transform", "input": "rec709", "output": "acescct"},
        {"op": "aces_transform", "input": "acescct", "output": "rec709"}])
    a = np.asarray(Image.open(ws.project_dir / "inputs" / "photo.jpg").convert("RGB"), float)
    b = np.asarray(Image.open(r["output"]).convert("RGB"), float)
    assert np.abs(a - b).mean() < 4  # into ACES and back is close to lossless
    # S-Log3 mid grey (code 0.41) lands where ACES puts 18% grey on Rec.709 (about 0.30)
    assert C._slog3(np.array([0.41]))[0] == pytest.approx(0.18, rel=0.05)
    grey = Image.new("RGB", (8, 8), (105, 105, 105))
    out = C.aces_transform(grey, C.AcesTransform(input="slog3", output="rec709"))
    assert np.asarray(out)[..., :3].mean() / 255 == pytest.approx(0.30, abs=0.03)


def test_aces_on_video_and_color_space_option(call):
    r = call("video_edit", input="inputs/clip1.mp4", output="aces.mp4",
             operations=[{"op": "aces_transform", "input": "slog3", "output": "rec709", "exposure": 0.5}])
    assert r["ok"]
    r = call("image_edit", input="inputs/photo.jpg", output="cs_aces.png",
             operations=[{"op": "color_space", "profile": "acescct", "tone_map": "aces"}])
    assert r["ok"]
    with pytest.raises(Exception, match="output is one of"):
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "aces_transform", "output": "xyz"}])
