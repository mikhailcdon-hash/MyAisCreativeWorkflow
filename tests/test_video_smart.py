import pytest

from conftest import ff, out_path


@pytest.fixture(scope="module")
def talking(ws):
    # 6s clip: sound, pause, sound, pause, sound
    p = ws.project_dir / "inputs" / "talking.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=6", "-f", "lavfi", "-i", "sine=frequency=250:duration=6",
       "-af", "volume='if(between(t,1.5,2.7)+between(t,3.8,5.0),0,1)':eval=frame", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-shortest", str(p))
    return "inputs/talking.mp4"


def test_jump_cut_removes_pauses(call, talking):
    r = call("video_jump_cut", input=talking, min_silence=0.5, padding=0.1)
    assert r["pauses_removed"] == 2
    assert 3.2 < r["info"]["duration"] < 4.2 and r["info"]["has_audio"], r


def test_video_cut(call, talking):
    r = call("video_cut", input=talking, remove=[[1, 2], [4, 5.5]])
    assert abs(r["info"]["duration"] - 3.5) < 0.2
    with pytest.raises(Exception, match="whole video"):
        call("video_cut", input=talking, remove=[[0, 100]])


def test_montage_cuts_on_beats(call):
    r = call("video_montage", clips=["inputs/clip*.mp4", "inputs/photo.jpg"], music="inputs/music.wav",
             beats_per_cut=2, width=640, height=360)
    assert r["estimated_bpm"] and 100 < r["estimated_bpm"] < 140
    assert r["cuts"] >= 4 and abs(r["info"]["duration"] - 6) < 0.4 and r["info"]["has_audio"]
    lens = [c.get("end", 0) - c.get("start", 0) if "end" in c else c["duration"] for c in r["timeline"]["clips"][:-1]]
    assert all(abs(l - 1.0) < 0.1 for l in lens), lens  # 120 bpm, 2 beats per cut


@pytest.mark.parametrize("style", ["wave", "bars", "line", "spectrum"])
def test_audiogram(call, style):
    r = call("video_audiogram", audio="inputs/voice.wav", image="inputs/photo.jpg" if style == "wave" else None,
             title="Episode 12", subtitle="The one about editing", style=style, width=540, height=540)
    i = r["info"]
    assert (i["width"], i["height"]) == (540, 540) and abs(i["duration"] - 2) < 0.2 and i["has_audio"]


@pytest.fixture(scope="module")
def event_clip(ws):
    # 20 s: calm grey and near-silent, except a busy, loud stretch from 8 s to 12 s
    p = ws.project_dir / "inputs" / "event.mp4"
    ff("-f", "lavfi", "-i", "color=c=gray:s=320x240:r=25:d=20", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=20",
       "-f", "lavfi", "-i", "sine=f=300:d=20", "-filter_complex",
       "[0][1]overlay=enable='between(t,8,12)'[v];[2]volume='if(between(t,8,12),1,0.02)':eval=frame[a]",
       "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(p))
    return "inputs/event.mp4"


def test_video_analyze_finds_the_action(call, event_clip):
    r = call("video_analyze", input=event_clip, buckets=10)
    assert r["shots"] == 3 and r["shot_changes"] == [8.0, 12.0]
    assert all(8 <= p <= 12.5 for p in r["peaks"]), r["peaks"]
    assert [0.0, 8.0] in r["quiet_stretches"] and len(r["timeline"]) == 10
    best = max(r["timeline"], key=lambda row: row["interest"])
    assert 8 <= best["start"] < 12


def test_video_highlights(call, event_clip):
    r = call("video_highlights", input=event_clip, duration=4, segment=2)
    a, b = r["segments"][0]
    assert len(r["segments"]) == 1 and 7.5 <= a <= 9 and 11.5 <= b <= 13, r["segments"]
    assert abs(r["info"]["duration"] - (b - a)) < 0.3 and r["info"]["has_audio"]
    with pytest.raises(Exception, match="all of it"):
        call("video_highlights", input=event_clip, duration=60)
    with pytest.raises(Exception, match="focus"):
        call("video_highlights", input=event_clip, duration=5, focus="cats")
