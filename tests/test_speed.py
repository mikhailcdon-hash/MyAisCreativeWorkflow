"""Graphics-card encoding: argument building and the CPU fallback (CI machines have no GPU)."""

from __future__ import annotations

import pytest

from ai_media_toolkit import hwaccel as HW
from ai_media_toolkit.core import MediaError


def test_gpu_args_for_each_vendor(monkeypatch):
    for enc, expect in [("h264_videotoolbox", "-q:v"), ("h264_nvenc", "-cq"), ("h264_qsv", "-global_quality"),
                        ("h264_amf", "-qp_i")]:
        monkeypatch.setattr(HW, "pick", lambda key, e=enc: e)
        got = HW.video_args("h264", 20, "auto")
        assert got[0] == enc and expect in got[1] and got[1][:2] == ["-c:v", enc]
    monkeypatch.setattr(HW, "pick", lambda key: "hevc_nvenc")
    enc, args = HW.video_args("h265_10bit", 22, "on")
    assert "main10" in args and "p010le" in args and "hvc1" in args
    # videotoolbox quality grows as CRF falls
    q = lambda crf: int(HW._quality_args("h264_videotoolbox", crf, False)[3])
    assert q(16) > q(23) > q(30)


def test_no_gpu_falls_back(monkeypatch, call, ws):
    monkeypatch.setattr(HW, "pick", lambda key: None)
    assert HW.video_args("h264", 20, "auto") is None and HW.video_args("h264", 20, "off") is None
    with pytest.raises(MediaError, match="No working graphics-card"):
        HW.video_args("h264", 20, "on")
    with pytest.raises(MediaError, match="hardware is"):
        HW.mode("turbo")
    with pytest.raises(MediaError, match="no graphics-card encoder"):
        HW.video_args("prores_422", 20, "on")
    r = call("video_export", input="inputs/clip1.mp4", codec="h264", width=320)
    assert r["encoder"] == "libx264" and r["gpu"] is False
    r = call("video_export", input="inputs/clip1.mp4", width=320)
    assert r["output"].endswith(".mp4")
    with pytest.raises(Exception, match="No working graphics-card"):
        call("video_export", input="inputs/clip1.mp4", codec="h264", hardware="on")
    doc = call("doctor")
    assert doc["gpu_video"]["encoders"]["h264"] == "CPU only"
