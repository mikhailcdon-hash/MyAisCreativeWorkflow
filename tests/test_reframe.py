import numpy as np
import pytest
from PIL import Image

from conftest import ff, out_path


def _frame(call, video, t):
    p = out_path(call("video_extract_frames", input=str(video), times=[t]))
    return np.asarray(Image.open(p).convert("RGB"), np.float32)


def _subject_x(px):
    # the subject is the warm block: red clearly above blue
    mask = (px[..., 0] - px[..., 2]) > 60
    cols = np.flatnonzero(mask.any(0))
    return (cols.min() + cols.max()) / 2 / px.shape[1] if len(cols) else None


@pytest.fixture(scope="module")
def mover(ws):
    p = ws.project_dir / "inputs" / "mover.mp4"
    ff("-f", "lavfi", "-i", "color=c=0x203040:s=640x360:r=25:d=5", "-f", "lavfi", "-i", "color=c=0xd09070:s=80x110:r=25:d=5",
       "-filter_complex", "[0][1]overlay=x='40+t*100':y=120", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p))
    return p


@pytest.fixture(scope="module")
def two_shots(ws):
    # shot 1: subject on the left; shot 2 (different background): subject on the right
    d = ws.project_dir / "inputs"
    ff("-f", "lavfi", "-i", "color=c=0x203040:s=640x360:r=25:d=2", "-f", "lavfi", "-i", "color=c=0xd09070:s=80x110:r=25:d=2",
       "-filter_complex", "[0][1]overlay=x=60:y=120", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "shot_a.mp4"))
    ff("-f", "lavfi", "-i", "color=c=0x304020:s=640x360:r=25:d=2", "-f", "lavfi", "-i", "color=c=0xd09070:s=80x110:r=25:d=2",
       "-filter_complex", "[0][1]overlay=x=500:y=120", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "shot_b.mp4"))
    p = d / "two_shots.mp4"
    ff("-i", str(d / "shot_a.mp4"), "-i", str(d / "shot_b.mp4"), "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]",
       "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p))
    return p


def test_auto_reframe_follows_a_moving_subject(call, mover):
    r = call("video_auto_reframe", input=str(mover), aspect="9:16")
    out = out_path(r)
    assert r["info"]["width"] < r["info"]["height"] and r["tracking"]["crop"]["axis"] == "x"
    for t in (0.5, 2.5, 4.5):
        x = _subject_x(_frame(call, out, t))
        assert x is not None and 0.3 < x < 0.7, (t, x)  # kept in the middle of the vertical frame


def test_auto_reframe_jumps_at_cuts(call, two_shots):
    r = call("video_auto_reframe", input=str(two_shots), aspect="9:16", width=270)
    out = out_path(r)
    assert r["tracking"]["shots"] == 2
    assert r["info"]["width"] == 270 and r["info"]["height"] == 480
    for t in (0.6, 1.6, 2.4, 3.6):
        x = _subject_x(_frame(call, out, t))
        assert x is not None and 0.2 < x < 0.8, (t, x)


def test_auto_reframe_vertical_to_landscape_and_errors(call, ws):
    p = ws.project_dir / "inputs" / "tall.mp4"
    ff("-f", "lavfi", "-i", "color=c=0x203040:s=360x640:r=25:d=2", "-f", "lavfi", "-i", "color=c=0xd09070:s=100x80:r=25:d=2",
       "-filter_complex", "[0][1]overlay=x=130:y=480", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p))
    r = call("video_auto_reframe", input="inputs/tall.mp4", aspect="16:9")
    assert r["tracking"]["crop"]["axis"] == "y" and r["info"]["width"] > r["info"]["height"]
    with pytest.raises(Exception, match="already"):
        call("video_auto_reframe", input="inputs/tall.mp4", aspect="9:16")
    with pytest.raises(Exception, match="aspect"):
        call("video_auto_reframe", input="inputs/tall.mp4", aspect="tall")
    with pytest.raises(Exception, match="follow"):
        call("video_auto_reframe", input="inputs/tall.mp4", follow="cats")


def test_video_export_social(call, mover):
    from ai_media_toolkit.core import probe

    r = call("video_export_social", input=str(mover), targets=["youtube", "shorts", "tiktok", "square", "640x480"],
             output_folder="social")
    by_size = {e["size"]: e for e in r["exports"]}
    assert set(by_size) == {"1920x1080", "1080x1920", "1080x1080", "640x480"}
    assert sorted(by_size["1080x1920"]["for"]) == ["shorts", "tiktok"]  # same size, one file
    for size, e in by_size.items():
        info = probe(__import__("pathlib").Path(e["file"]))
        assert f"{info['width']}x{info['height']}" == size and "/social/" in e["file"]
    r2 = call("video_export_social", input=str(mover), targets=["reels"], reframe="blur", loudness=None)
    assert r2["exports"][0]["size"] == "1080x1920"
    import pytest

    with pytest.raises(Exception, match="Unknown target"):
        call("video_export_social", input=str(mover), targets=["myspace"])
    with pytest.raises(Exception, match="outside the workspace"):
        call("video_export_social", input=str(mover), targets=["square"], output_folder="/" + "../" * 12 + "tmp/escape_test")
