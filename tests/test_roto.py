"""Video cutouts (rotoscoping)."""
import subprocess

import numpy as np
import pytest
from PIL import Image

from ai_media_toolkit.core import find_tools, probe
from conftest import ff, out_path


@pytest.fixture(scope="module")
def moving(ws) -> str:
    """A 120 px patterned square moving across a flat blue frame (640x360): x = 50 + 100t, y = 100 + 30t."""
    p = ws.project_dir / "inputs" / "roto_square.mp4"
    if not p.exists():
        ff("-f", "lavfi", "-i", "color=c=0x1e4b82:size=640x360:rate=15:duration=2",
           "-f", "lavfi", "-i", "testsrc2=size=120x120:rate=15:duration=2",
           "-f", "lavfi", "-i", "sine=frequency=500:duration=2",
           "-filter_complex", "[0][1]overlay=x='50+100*t':y='100+30*t'[v]", "-map", "[v]", "-map", "2:a",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return "inputs/roto_square.mp4"


def _frame(path, t, pix="rgb24", ch=3):
    info = probe(path)
    w, h = int(info["width"]), int(info["height"])
    raw = subprocess.run([find_tools().ffmpeg, "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, ch).astype(np.float32)


def _square(t):
    x, y = 50 + 100 * t, 100 + 30 * t
    m = np.zeros((360, 640), bool)
    m[int(y) + 4:int(y) + 116, int(x) + 4:int(x) + 116] = True
    return m


def test_cutout_transparent_with_matte(call, ws, moving):
    r = call("video_cutout", input=moving, save_matte=True, smooth=0.3)
    mov, matte = (ws.project_dir / p if not p.startswith("/") else p for p in r["outputs"])
    from pathlib import Path
    mov, matte = Path(mov), Path(matte)
    assert mov.suffix == ".mov" and probe(mov)["has_audio"]
    a = _frame(mov, 1.0, "rgba", 4)[..., 3]
    sq = _square(1.0)
    assert a[sq].mean() > 200 and a[~_square(1.0) & (np.arange(640)[None, :] > 400)].mean() < 20
    mt = _frame(matte, 1.0)[..., 0]
    assert mt[sq].mean() > 200
    assert r["cutout"]["empty_frames"] == 0 and 4 < r["cutout"]["subject_percent"]["average"] < 12


def test_cutout_backgrounds_and_tracking(call, ws, moving):
    red = out_path(call("video_cutout", input=moving, background="#ff0000", box=[50, 100, 120, 120], end=1.5))
    f = _frame(red, 1.0)
    sq = _square(1.0)
    outside = ~sq & (np.arange(640)[None, :] > 450)
    assert f[outside][:, 0].mean() > 200 and f[outside][:, 2].mean() < 50  # background replaced
    assert np.abs(f[sq] - _frame(ws.project_dir / moving, 1.0)[sq]).mean() < 25  # subject kept
    Image.new("RGB", (320, 180), (20, 200, 40)).save(ws.project_dir / "inputs" / "green_bg.png")
    g = _frame(out_path(call("video_cutout", input=moving, background="inputs/green_bg.png", end=1)), 0.5)
    assert g[~_square(0.5) & (np.arange(640)[None, :] > 450)][:, 1].mean() > 150
    b = out_path(call("video_cutout", input=moving, background="blur:20", end=1))
    assert probe(b)["duration"] > 0.5
    webm = out_path(call("video_cutout", input=moving, end=1, output="cut.webm"))
    assert str(webm).endswith(".webm")


def test_cutout_errors(call, ws, moving):
    for kw, msg in [({"box": [1, 2, 3]}, "box"), ({"smooth": 1.5}, "smooth"), ({"background": "blur:lots"}, "blur"),
                    ({"mask": {"kind": "blob"}}, "mask"), ({"output": "x.mp4"}, ".mov"), ({"start": 9}, "past the end")]:
        with pytest.raises(Exception, match=msg):
            call("video_cutout", input=moving, **kw)
