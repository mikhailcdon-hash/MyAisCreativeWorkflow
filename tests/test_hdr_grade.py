"""HDR grading in 32-bit linear light: highlights survive, ops behave, and every output format decodes back."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ai_media_toolkit import hdr_grade as HG
from ai_media_toolkit.core import MediaError, probe


def _hdr_clip(path: Path, frames: int = 12) -> None:
    """A 2-stop-per-band HDR10 test clip: a ramp from black to 5x white (about 1000 nits) and colour patches."""
    W, H = 256, 144
    x = np.zeros((H, W, 3), np.float32)
    x[:72] = np.linspace(0, 5, W, dtype=np.float32)[None, :, None]
    x[72:, :85] = [0.4, 0.1, 0.05]
    x[72:, 85:170] = [0.18, 0.18, 0.18]
    x[72:, 170:] = [0.05, 0.12, 0.5]
    cmd = HG._encode_cmd(path, W, H, 24, "hdr10", 1000, 16, path, {"has_audio": False}, 0, None)
    data = np.ascontiguousarray(np.stack([x[..., 1], x[..., 2], x[..., 0]])).astype(np.float32).tobytes()
    subprocess.run(cmd, input=data * frames, check=True, capture_output=True)


@pytest.fixture()
def hdr(ws):
    p = ws.project_dir / "inputs" / "hdr_ramp.mp4"
    if not p.exists():
        _hdr_clip(p)
    return p


def _first(path: Path) -> np.ndarray:
    return next(HG.read_linear(path, probe(path)))


def test_source_keeps_highlights(hdr):
    info = probe(hdr)
    assert info["hdr"] == "PQ"
    x = _first(hdr)
    ramp = HG.luma(x[:72]).mean(0)
    assert ramp[-1] > 4.0 and ramp[128] == pytest.approx(2.5, rel=0.1)
    assert np.all(np.diff(ramp[5:]) > -0.02)  # rising, no clipping
    assert HG.luma(x[100:140, 100:150]).mean() == pytest.approx(0.18, rel=0.08)


def test_ops_on_linear_light():
    x = np.full((2, 2, 3), 0.18, np.float32)
    assert HG.apply_op(x, {"op": "exposure", "stops": 1})[0, 0, 0] == pytest.approx(0.36)
    hi = np.full((1, 1, 3), 4.0, np.float32)
    assert HG.apply_op(hi, {"op": "contrast", "amount": 1.5})[0, 0, 0] > 4.0
    assert HG.apply_op(x, {"op": "contrast", "amount": 1.5})[0, 0, 0] == pytest.approx(0.18, rel=1e-3)
    warm = HG.apply_op(x, {"op": "white_balance", "temperature": 0.5})[0, 0]
    assert warm[0] > warm[1] > warm[2] and float(HG.luma(warm[None, None])[0, 0]) == pytest.approx(0.18, rel=1e-3)
    col = np.array([[[0.4, 0.1, 0.05]]], np.float32)
    grey = HG.apply_op(col, {"op": "saturation", "amount": 0})[0, 0]
    assert np.ptp(grey) < 1e-6
    cdl = HG.apply_op(x, {"op": "cdl", "slope": [2, 1, 1], "offset": 0, "power": 1})[0, 0]
    assert cdl[0] == pytest.approx(0.36) and cdl[1] == pytest.approx(0.18)
    pulled = HG.apply_op(hi, {"op": "highlights", "amount": -1})[0, 0, 0]
    assert pulled < 2.0 and HG.apply_op(np.full((1, 1, 3), 0.05, np.float32), {"op": "highlights", "amount": -1})[0, 0, 0] == pytest.approx(0.05)
    r = HG.rolloff(np.linspace(0, 20, 50, dtype=np.float32)[:, None, None].repeat(3, 2), 5.0, 0.6)
    assert r.max() <= 5.0 and np.all(np.diff(HG.luma(r)[:, 0]) >= 0)
    for bad, msg in [({"op": "glow"}, "Unknown HDR"), ({"op": "exposure", "stops": 20}, "between"),
                     ({"op": "exposure", "amount": 1}, "doesn't take"), ({"op": "cdl", "power": [1, 0, 1]}, "power")]:
        with pytest.raises(MediaError, match=msg):
            HG.apply_op(x, bad)


@pytest.mark.parametrize("fmt", ["hdr10", "hlg", "sdr"])
def test_render_formats(call, ws, hdr, fmt):
    r = call("video_hdr_grade", input="inputs/hdr_ramp.mp4", output_format=fmt, max_nits=1000,
             nodes=[{"operations": [{"op": "exposure", "stops": -1}]}])
    out = Path(r["output"])
    info = probe(out)
    assert r["frames"] == 12 and r["source"] == "PQ" and info.get("hdr") == {"hdr10": "PQ", "hlg": "HLG", "sdr": None}[fmt]
    x = _first(out)
    grey = HG.luma(x[100:140, 100:150]).mean()
    ramp = HG.luma(x[:72]).mean(0)
    if fmt == "sdr":
        assert ramp.max() <= 1.01 and np.all(np.diff(ramp[5:]) > -0.02)  # rolled off, not clipped flat
        assert ramp[-1] > ramp[150] > ramp[60]
    else:
        assert grey == pytest.approx(0.09, rel=0.12)  # one stop down
        assert ramp[-1] == pytest.approx(2.5, rel=0.15)  # 5x white, one stop down, still HDR


def test_windows_mix_and_preview(call, ws, hdr):
    nodes = [{"operations": [{"op": "saturation", "amount": 0}],
              "window": {"kind": "rect", "x": 0, "y": "50%", "width": "33%", "height": "50%"}},
             {"operations": [{"op": "exposure", "stops": {"keyframes": [{"t": 0, "v": 0}, {"t": 0.5, "v": 1}]}}],
              "mix": 0.5}]
    r = call("video_hdr_grade", input="inputs/hdr_ramp.mp4", nodes=nodes, output_format="hdr10")
    x = _first(Path(r["output"]))
    red = x[100:140, 20:60].reshape(-1, 3).mean(0)
    blue = x[100:140, 190:230].reshape(-1, 3).mean(0)
    assert np.ptp(red) < 0.02 and blue[2] > blue[0] * 3
    pv = call("video_hdr_grade", input="inputs/hdr_ramp.mp4", nodes=nodes, preview_at=0.2)
    texts = [c for c in pv if getattr(c, "type", "") == "text"]
    assert any(getattr(c, "type", "") == "image" for c in pv) and "brightest_nits" in texts[0].text
    for bad, msg in [([], "nodes"), ([{"operations": [], "blur": 2}], "doesn't take"),
                     ([{"operations": [{"op": "nope"}]}], "Unknown HDR")]:
        with pytest.raises(Exception, match=msg):
            call("video_hdr_grade", input="inputs/hdr_ramp.mp4", nodes=bad)
    with pytest.raises(Exception, match="output is"):
        call("video_hdr_grade", input="inputs/hdr_ramp.mp4", nodes=nodes, output_format="dolby")
    with pytest.raises(Exception, match="max_nits"):
        call("video_hdr_grade", input="inputs/hdr_ramp.mp4", nodes=nodes, max_nits=50)


def test_sdr_clip_in_hdr_grade(call, ws):
    r = call("video_hdr_grade", input="inputs/clip1.mp4", output_format="hlg",
             nodes=[{"operations": [{"op": "highlights", "amount": 0.5}]}])
    assert r["source"] == "SDR" and probe(Path(r["output"]))["hdr"] == "HLG"
