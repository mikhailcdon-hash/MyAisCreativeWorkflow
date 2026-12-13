"""Spectral editing: change a sound by time and pitch, leave the rest alone."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ai_media_toolkit import spectral as SP
from ai_media_toolkit.core import MediaError
from ai_media_toolkit.noise_print import _decode

SR = 48000


def _write(path: Path, x: np.ndarray) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                    "-i", "-", "-c:a", "pcm_s16le", str(path)], input=x.astype(np.float32).tobytes(), check=True)


def _band_level(x: np.ndarray, hz: float, a: float, b: float) -> float:
    seg = x[int(a * SR):int(b * SR)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    return float(20 * np.log10(spec[(f > hz - 15) & (f < hz + 15)].max() + 1e-9))


@pytest.fixture(scope="module")
def tones(ws):
    """3 s: a 440 Hz 'voice' all through, a 60 Hz hum all through, and a 3 kHz beep from 1.0 to 1.3 s."""
    t = np.arange(3 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 60 * t)
    beep = (t >= 1.0) & (t < 1.3)
    x = x + 0.3 * np.sin(2 * np.pi * 3000 * t) * beep
    p = ws.project_dir / "inputs" / "spectral_test.wav"
    _write(p, x)
    return p


def test_remove_beep_keeps_everything_else(call, tones):
    r = call("audio_spectral_edit", input=f"inputs/{tones.name}",
             selections=[{"start": 0.95, "end": 1.35, "low_hz": 2700, "high_hz": 3300, "action": "remove"}])
    assert r["selections"][0]["change_db"] < -30
    before, after = _decode(tones, SR, 1)[0], _decode(Path(r["output"]), SR, 1)[0]
    assert _band_level(after, 3000, 1.05, 1.25) < _band_level(before, 3000, 1.05, 1.25) - 30
    # the 440 Hz voice inside the same stretch, and the sound elsewhere, are untouched
    assert _band_level(after, 440, 1.05, 1.25) == pytest.approx(_band_level(before, 440, 1.05, 1.25), abs=0.5)
    assert np.abs(after[: int(0.8 * SR)] - before[: int(0.8 * SR)]).max() < 2e-3


def test_hum_found_and_removed(call, tones):
    found = call("audio_spectral_edit", input=f"inputs/{tones.name}", find_tones=True)["tones"]
    assert any(abs(f["hz"] - 60) < 4 for f in found)
    r = call("audio_spectral_edit", input=f"inputs/{tones.name}",
             selections=[{"low_hz": 50, "high_hz": 70, "action": "remove", "soft_hz": 5}])
    after = _decode(Path(r["output"]), SR, 1)[0]
    before = _decode(tones, SR, 1)[0]
    assert _band_level(after, 60, 0.5, 2.5) < _band_level(before, 60, 0.5, 2.5) - 25
    assert _band_level(after, 440, 0.5, 2.5) == pytest.approx(_band_level(before, 440, 0.5, 2.5), abs=0.5)


def test_repair_paints_out_a_click(ws):
    t = np.arange(2 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 300 * t)
    x[SR:SR + 200] += np.random.default_rng(0).normal(0, 0.6, 200)  # a click at 1.0 s
    p = ws.project_dir / "inputs" / "click.wav"
    _write(p, x)
    out = ws.project_dir / "outputs" / "click_fixed.wav"
    SP.edit(p, out, [{"start": 0.99, "end": 1.02, "action": "repair"}])
    y = _decode(out, SR, 1)[0]
    clean = 0.3 * np.sin(2 * np.pi * 300 * t)
    err_before = np.abs(x[SR - 500:SR + 700] - clean[SR - 500:SR + 700]).max()
    err_after = np.abs(y[SR - 500:SR + 700] - clean[SR - 500:SR + 700]).max()
    assert err_after < err_before * 0.4
    assert np.abs(y[: SR // 2] - x[: SR // 2]).max() < 2e-3


def test_gain_and_errors(tones, ws):
    out = ws.project_dir / "outputs" / "boost.wav"
    rep = SP.edit(tones, out, [{"low_hz": 400, "high_hz": 480, "action": "gain", "db": 6}])
    assert rep["selections"][0]["change_db"] == pytest.approx(6, abs=0.7)
    bad = [([], "Give selections"), ([{"action": "explode"}], "Unknown action"),
           ([{"start": 5, "end": 6}], "outside"), ([{"low_hz": 900, "high_hz": 100}], "low_hz"),
           ([{"start": 0, "end": 2.5, "action": "repair"}], "up to 2 s"),
           ([{"action": "gain", "db": 90}], "between -80")]
    for sels, msg in bad:
        with pytest.raises(MediaError, match=msg):
            SP.edit(tones, out, sels)
