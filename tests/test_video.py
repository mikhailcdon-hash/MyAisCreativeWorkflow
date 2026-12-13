from pathlib import Path

import numpy as np
import pytest

from ai_media_toolkit import video_ops as V
from ai_media_toolkit.core import probe
from conftest import ff, out_path

VOPS = {
    "crop": {"aspect": "9:16"},
    "resize": {"width": 320, "mode": "fit"},
    "rotate": {"degrees": 90},
    "flip": {"direction": "horizontal"},
    "adjust": {"brightness": 0.1, "contrast": 0.2, "saturation": 0.3, "hue_shift": 15, "temperature": 0.5},
    "color_balance": {"shadows": [-0.1, 0, 0.1]},
    "filter": {"name": "vintage"},
    "curves": {"rgb": [[0, 0], [128, 150], [255, 255]]},
    "lut": {"path": "inputs/warm.cube"},
    "blur": {"radius": 4},
    "sharpen": {"amount": 1.0},
    "denoise": {"strength": 4},
    "vignette": {"strength": 0.6},
    "grain": {"amount": 0.3},
    "pixelate": {"block_size": 12},
    "stabilize": {"method": "auto"},
    "fade": {"fade_in": 0.5, "fade_out": 0.5},
    "fps": {"fps": 24},
    "text": {"text": "Title", "size": 48, "start": 0.5, "end": 3, "fade": 0.3, "anchor": "top", "background": [0, 0, 0, 120]},
    "overlay": {"path": "inputs/logo.png", "anchor": "bottom_right", "width": 120, "opacity": 0.8, "start": 1, "end": 3},
    "volume": {"db": -6},
    "mute": {},
    "normalize_audio": {"target_lufs": -16},
    "reframe": {"aspect": "9:16", "mode": "blur"},
    "zoom": {"zoom_from": 1, "zoom_to": 1.6, "start": 0.5, "end": 3, "focus_x": 0.3},
    "shake": {"amount": 10, "start": 1, "end": 2},
    "mirror": {"mode": "left"},
    "letterbox": {"aspect": "2.39:1"},
    "hsl": {"blues": {"hue": 30, "saturation": 0.5}, "reds": {"saturation": -0.5}},
    "split_tone": {"amount": 0.6},
    "white_balance": {"temperature": 4500},
    "posterize": {"levels": 4},
    "glow": {"radius": 15, "amount": 0.6},
    "chromatic_aberration": {"amount": 8},
    "glitch": {"amount": 0.8},
    "vhs": {"amount": 0.8},
    "motion_blur": {"frames": 4},
    "trails": {"decay": 0.95},
    "edges": {"style": "sketch"},
    "redact": {"regions": [{"x": 100, "y": 80, "width": 160, "height": 120, "start": 1, "end": 3}], "style": "pixelate"},
    "timecode": {"style": "clock", "anchor": "bottom_right"},
    "progress_bar": {"height": 8},
    "color_ops": {"operations": [{"op": "split_tone", "amount": 0.5}, {"op": "levels", "black_point": 10}], "strength": 0.8},
    "color_space": {"profile": "dlog", "tone_map": "luminance"},
    "aces_transform": {"input": "slog3", "output": "rec709"},
}


def test_every_video_op_is_covered():
    assert set(VOPS) == set(V.VIDEO_OPS)


@pytest.mark.parametrize("name", sorted(VOPS))
def test_video_op(call, name):
    r = call("video_edit", input="inputs/clip1.mp4", operations=[{"op": name, **VOPS[name]}], output=f"vop_{name}.mp4",
             preset="ultrafast")
    p = out_path(r)
    info = probe(p)
    assert info["has_video"] and abs(info["duration"] - 4) < 0.35
    if name == "mute":
        assert not info["has_audio"]
    if name == "crop":
        assert info["width"] < info["height"]
    if name == "rotate":
        assert (info["width"], info["height"]) == (360, 640)
    if name == "reframe":
        assert info["width"] < info["height"]


def test_chained_edit_with_trim(call):
    r = call("video_edit", input="inputs/clip1.mp4", start=1, end=3, preset="ultrafast", operations=[
        {"op": "crop", "aspect": "1:1"}, {"op": "resize", "width": 300}, {"op": "filter", "name": "teal_orange"},
        {"op": "text", "text": "Hi", "anchor": "center"}, {"op": "overlay", "path": "inputs/clip2.mp4", "width": 100,
                                                            "anchor": "top_left", "start": 0.5, "end": 1.5},
        {"op": "fade", "fade_in": 0.3, "fade_out": 0.3}])
    i = r["info"]
    assert (i["width"], i["height"]) == (300, 300) and abs(i["duration"] - 2) < 0.2


def test_trim_speed_reverse(call):
    r = call("video_trim", input="inputs/clip1.mp4", start=1, end=2.5)
    assert abs(r["info"]["duration"] - 1.5) < 0.15
    r = call("video_trim", input="inputs/clip1.mp4", start=0, duration=2, fast_copy=True)
    assert r["info"]["duration"] <= 2.2
    r = call("video_speed", input="inputs/clip1.mp4", factor=2)
    assert abs(r["info"]["duration"] - 2) < 0.2
    r = call("video_speed", input="inputs/clip1.mp4", factor=0.5)
    assert abs(r["info"]["duration"] - 8) < 0.3
    r = call("video_reverse", input="inputs/clip2.mp4")
    assert abs(r["info"]["duration"] - 3) < 0.2


@pytest.mark.parametrize("transition", ["none", "fade", "wipeleft", "circleopen"])
def test_concat(call, transition):
    r = call("video_concat", inputs=["inputs/clip1.mp4", "inputs/square_silent.mp4", "inputs/clip2.mp4"],
             transition=transition, transition_duration=0.5)
    i = r["info"]
    expected = 9 - (0 if transition == "none" else 1.0)
    assert (i["width"], i["height"]) == (640, 360) and abs(i["duration"] - expected) < 0.3 and i["has_audio"]


def test_mixed_transitions(call):
    r = call("video_concat", inputs=["inputs/clip1.mp4", "inputs/clip2.mp4", "inputs/clip1.mp4"],
             transitions=["slideleft", "none"], transition_duration=0.5)
    out_path(r)


def test_audio_in_and_out(call):
    r = call("video_add_audio", video="inputs/clip1.mp4", audio="inputs/music.wav", mode="mix", audio_volume=0.5,
             fade_out=1, duck=True)
    assert r["info"]["has_audio"] and abs(r["info"]["duration"] - 4) < 0.2
    r = call("video_add_audio", video="inputs/square_silent.mp4", audio="inputs/music.wav", mode="replace")
    assert r["info"]["has_audio"]
    for fmt in ("wav", "mp3", "m4a"):
        r = call("video_extract_audio", input="inputs/clip1.mp4", format=fmt)
        assert r["info"]["kind"] == "audio"


def test_frames_scenes_split_export(call):
    r = call("video_extract_frames", input="inputs/clip1.mp4", count=4, width=320)
    assert len(r["outputs"]) == 4
    r = call("video_extract_frames", input="inputs/clip1.mp4", times=[0.5, 1.5], format="jpg")
    assert len(r["outputs"]) == 2
    joined = call("video_concat", inputs=["inputs/clip1.mp4", "inputs/clip2.mp4"], output="for_scenes.mp4")
    s = call("video_detect_scenes", input=joined["output"], threshold=0.3)
    assert any(abs(sc["start"] - 4) < 0.2 for sc in s["scenes"]), s
    r = call("video_split", input="inputs/clip1.mp4", times=[1.5, 3])
    assert len(r["outputs"]) == 3
    r = call("video_export", input="inputs/clip1.mp4", format="gif", width=320, fps=10, duration=1.5)
    assert r["output"].endswith(".gif")
    r = call("video_export", input="inputs/clip1.mp4", format="webm", width=320)
    assert r["info"]["kind"] == "video"


def test_slideshow_subtitles_stack_greenscreen(call):
    r = call("video_from_images", images=["inputs/photo.jpg", "inputs/portrait.jpg", "inputs/product.png"],
             duration=1.5, width=640, height=360, fps=24, transition="dissolve", transition_duration=0.5,
             audio="inputs/music.wav")
    i = r["info"]
    assert (i["width"], i["height"]) == (640, 360) and abs(i["duration"] - 4.5) < 0.3 and i["has_audio"]
    r = call("video_subtitles", input="inputs/clip1.mp4", srt="inputs/subs.srt", style={"size": 30, "color": "yellow"})
    out_path(r)
    r = call("video_subtitles", input="inputs/clip1.mp4", cues=[{"start": 0, "end": 2, "text": "Soft sub"}], burn=False)
    out_path(r)
    r = call("video_stack", inputs=["inputs/clip1.mp4", "inputs/clip2.mp4"], layout="horizontal", height=240)
    assert r["info"]["height"] == 240
    r = call("video_stack", inputs=["inputs/clip1.mp4", "inputs/clip2.mp4", "inputs/square_silent.mp4"], layout="grid", height=360)
    out_path(r)
    r = call("video_green_screen", foreground="inputs/greenscreen.mp4", background="inputs/photo.jpg")
    assert abs(r["info"]["duration"] - 2) < 0.2


def test_timeline(call):
    tl = {
        "width": 640, "height": 360, "fps": 24,
        "clips": [
            {"path": "inputs/clip1.mp4", "start": 0.5, "end": 3, "transition": "fade", "transition_duration": 0.5,
             "operations": [{"op": "filter", "name": "warm"}]},
            {"path": "inputs/photo.jpg", "duration": 2, "ken_burns": "zoom_in", "transition": "slideup", "transition_duration": 0.5},
            {"path": "inputs/clip2.mp4", "speed": 2},
        ],
        "text": [{"text": "My Edit", "start": 0, "end": 2, "size": 40, "anchor": "center", "fade": 0.4}],
        "overlays": [{"path": "inputs/logo.png", "anchor": "top_right", "width": 100, "opacity": 0.7}],
        "audio": [{"path": "inputs/music.wav", "volume": 0.4, "fade_in": 0.5, "fade_out": 1}],
        "fade_out": 0.5,
        "color_grade": [{"op": "vignette", "strength": 0.4}],
    }
    r = call("timeline_render", timeline=tl)
    i = r["info"]
    # 2.5 + 2 + 1.5 = 6, minus two 0.5 s overlaps that the clips were extended for (images) / overlap (video)
    assert (i["width"], i["height"]) == (640, 360) and 4.8 < i["duration"] < 6.6 and i["has_audio"]


@pytest.mark.parametrize("smooth", ["blend", "motion"])
def test_smooth_frame_rate_change(call, smooth):
    r = call("video_edit", input="inputs/clip1.mp4", end=1.0,
             operations=[{"op": "fps", "fps": 60, "smooth": smooth}])
    info = r["info"]
    assert abs(info["fps"] - 60) < 0.5
    assert abs(info["duration"] - 1.0) < 0.15


def test_phone_video_with_rotate_flag(call, tmp_path):
    """Phones store portrait video sideways plus a rotate flag; tools must see it upright."""
    import subprocess
    base, rot = tmp_path / "base.mp4", tmp_path / "phone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(base)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(base), "-c", "copy", str(rot)],
                   check=True)
    info = call("media_probe", path=str(rot))
    assert (info["width"], info["height"]) == (180, 320) and info["stored_size"] == "320x180"
    r = call("video_auto_reframe", input=str(rot), aspect="1:1")
    assert (r["info"]["width"], r["info"]["height"]) == (180, 180)
    r = call("video_thumbnails", input=str(rot), count=1)
    assert r["info"]["width"] <= 180


def test_hdr_iphone_video_is_edited_in_normal_range(call, tmp_path, ws):
    """iPhone HDR (HLG, 10-bit HEVC) gets a normal-range copy once, so edits don't come out grey."""
    import subprocess
    from ai_media_toolkit.core import ffmpeg_has_filter
    if not (ffmpeg_has_filter("zscale") and ffmpeg_has_filter("tonemap")):
        pytest.skip("this ffmpeg has no zscale/tonemap")
    src = tmp_path / "IMG_HDR.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=1",
                    "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params",
                    "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
                    "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
                    str(src)], check=True)
    assert call("media_probe", path=str(src))["hdr"] == "HLG"
    r = call("video_edit", input=str(src), operations=[{"op": "text", "text": "Hi"}])
    assert Path(r["output"]).name == "IMG_HDR.edit.mp4"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=pix_fmt,color_transfer", "-of", "csv=p=0", r["output"]],
                         capture_output=True, text=True).stdout
    assert "arib-std-b67" not in out and "10le" not in out
    cached = list((ws.project_dir / "cache").rglob("IMG_HDR.mp4"))
    assert len(cached) == 1
    call("video_trim", input=str(src), start=0, end=0.5)  # second use reuses the same copy
    assert len(list((ws.project_dir / "cache").rglob("*.mp4"))) == 1


def test_video_without_sound(call, tmp_path):
    """Screen recordings often have no audio track; audio steps must cope or say why."""
    import subprocess
    src = tmp_path / "screen.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
    r = call("video_edit", input=str(src), operations=[{"op": "normalize_audio"}, {"op": "volume", "db": 3}])
    assert r["info"]["duration"] > 1.5
    r = call("video_export_social", input=str(src), targets=["square"])
    assert r["exports"]
    with pytest.raises(Exception) as e:
        call("video_jump_cut", input=str(src))
    assert "no audio" in str(e.value)


@pytest.mark.parametrize("codec,ext,vcodec", [
    ("h265", ".mp4", "hevc"), ("av1", ".mp4", "av1"), ("prores_hq", ".mov", "prores"),
    ("prores_4444", ".mov", "prores"), ("dnxhr_hq", ".mov", "dnxhd"), ("ffv1", ".mkv", "ffv1"),
    ("ProRes", ".mov", "prores"),
])
def test_export_codecs(call, codec, ext, vcodec):
    r = call("video_export", input="inputs/clip1.mp4", codec=codec, duration=1, width=320)
    p = out_path(r)
    assert p.suffix == ext
    import subprocess as sp
    got = sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                  "-of", "default=nw=1:nk=1", str(p)], capture_output=True, text=True).stdout.strip()
    assert got == vcodec
    assert probe(p)["has_audio"]


def test_export_codec_errors(call):
    with pytest.raises(Exception) as e:
        call("video_export", input="inputs/clip1.mp4", codec="cinepak")
    assert "prores_422" in str(e.value)
    r = call("video_export", input="inputs/clip1.mp4", codec="prores_lt", output="master.mp4", duration=0.5)
    assert out_path(r).suffix == ".mov"


@pytest.mark.parametrize("codec,trc", [("hdr10", "smpte2084"), ("hlg", "arib-std-b67")])
def test_hdr_export(call, ws, codec, trc):
    import json
    import subprocess

    from ai_media_toolkit.core import find_tools

    white = ws.project_dir / "inputs" / "white_sdr.mp4"
    if not white.exists():
        ff("-f", "lavfi", "-i", "color=c=white:size=320x180:rate=10:duration=1", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(white))
    r = call("video_export", input="inputs/white_sdr.mp4", codec=codec)
    out = out_path(r)
    tools = find_tools()
    meta = json.loads(subprocess.run([tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=color_transfer,color_primaries,pix_fmt,codec_name", "-of", "json", str(out)],
                                     capture_output=True, text=True).stdout)["streams"][0]
    assert meta["color_transfer"] == trc and meta["color_primaries"] == "bt2020"
    assert meta["pix_fmt"] == "yuv420p10le" and meta["codec_name"] == "hevc"
    raw = subprocess.run([tools.ffmpeg, "-v", "error", "-i", str(out), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p10le", "-"], capture_output=True).stdout
    y = np.frombuffer(raw[: 320 * 180 * 2], np.uint16).astype(np.float32).mean()
    if codec == "hdr10":
        assert 540 < y < 600, y  # SDR white at about 203 nits on the PQ curve (code ~572 of 1023)
    else:
        assert 600 < y < 760, y  # HLG reference white is about 75% signal
