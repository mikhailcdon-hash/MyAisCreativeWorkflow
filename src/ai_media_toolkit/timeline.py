"""Timeline editing: a whole edit (clips, transitions, titles, overlays, music) described as one JSON object.

This is the "non-linear editor" for an AI: write the timeline, render it, look at the preview, adjust, re-render.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from . import video_ops as V
from .core import IMAGE_EXTS, MediaError, probe


class Clip(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    start: float = Field(0, description="in-point inside the source (seconds)")
    end: Optional[float] = Field(None, description="out-point inside the source (seconds)")
    duration: Optional[float] = Field(None, description="for images: how long to show (default 3s)")
    operations: list[dict[str, Any]] = Field(default_factory=list, description="video_edit ops for this clip")
    transition: str = Field("none", description="transition INTO THE NEXT clip: none, fade, dissolve, wipeleft, slideup, ...")
    transition_duration: float = 0.5
    ken_burns: Optional[str] = Field("auto", description="images only: zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down, auto, or null")
    volume: float = 1.0
    mute: bool = False
    speed: float = 1.0


class TextItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    text: str
    start: float = 0
    end: Optional[float] = None


class OverlayItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    path: str


class AudioItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    start: float = 0
    volume: float = 1.0
    trim_start: float = 0
    duration: Optional[float] = None
    fade_in: float = 0
    fade_out: float = 0
    loop: bool = False


class Timeline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    width: int = 1920
    height: int = 1080
    fps: float = 30
    fit: Literal["fit", "fill"] = "fill"
    clips: list[Clip]
    text: list[TextItem] = Field(default_factory=list)
    overlays: list[OverlayItem] = Field(default_factory=list)
    audio: list[AudioItem] = Field(default_factory=list)
    keep_clip_audio: bool = True
    duck_music: bool = Field(False, description="lower music automatically while clips have sound (speech)")
    fade_in: float = 0
    fade_out: float = 0
    color_grade: list[dict[str, Any]] = Field(default_factory=list, description="video_edit ops applied to the finished edit")


def render_timeline(spec: dict[str, Any], out: Path, resolve, tmp, *, crf: int = 18) -> dict[str, Any]:
    tl = Timeline(**spec)
    if not tl.clips:
        raise MediaError("timeline.clips is empty")
    W, H, F = V.even(tl.width), V.even(tl.height), tl.fps
    prepared: list[Path] = []
    norm = {"op": "resize", "width": W, "height": H, "mode": "fill" if tl.fit == "fill" else "pad"}
    for k, c in enumerate(tl.clips):
        src = resolve(c.path)
        last = k == len(tl.clips) - 1
        overlap = c.transition_duration if (not last and c.transition not in ("none", "cut")) else 0
        if src.suffix.lower() in IMAGE_EXTS:
            seg = tmp(".mp4")
            V.still_clip(src, seg, duration=(c.duration or 3.0) + overlap, width=W, height=H, fps=F,
                         ken_burns=(["zoom_in", "pan_right", "zoom_out", "pan_left"][k % 4] if c.ken_burns == "auto" else c.ken_burns),
                         fit=tl.fit)
            if c.operations:
                seg2 = tmp(".mp4")
                V.edit_video(seg, seg2, c.operations, resolve, tmp, crf=14)
                seg = seg2
        else:
            seg = tmp(".mp4")
            ops = list(c.operations) + [norm, {"op": "fps", "fps": F}]
            if c.mute or not tl.keep_clip_audio:
                ops.append({"op": "mute"})
            elif c.volume != 1.0:
                ops.append({"op": "volume", "factor": c.volume})
            V.edit_video(src, seg, ops, resolve, tmp, start=c.start or None, end=c.end, crf=14)
            if c.speed != 1.0:
                seg2 = tmp(".mp4")
                V.speed(seg, seg2, c.speed, keep_audio=True, smooth_slowmo=False)
                seg = seg2
        prepared.append(seg)
    transitions = [c.transition for c in tl.clips[:-1]]
    tds = {c.transition_duration for c in tl.clips[:-1] if c.transition not in ("none", "cut")}
    td = max(tds) if tds else 0.5
    body = tmp(".mp4")
    V.concat(prepared, body, transitions=transitions, transition_duration=td, width=W, height=H, fps=F, fit=tl.fit)
    total = float(probe(body).get("duration") or 0)

    post: list[dict[str, Any]] = list(tl.color_grade)
    for t in tl.text:
        d = t.model_dump()
        d["op"] = "text"
        post.append(d)
    for o in tl.overlays:
        d = o.model_dump()
        d["op"] = "overlay"
        post.append(d)
    if tl.fade_in or tl.fade_out:
        post.append({"op": "fade", "fade_in": tl.fade_in, "fade_out": tl.fade_out})
    if post:
        b2 = tmp(".mp4")
        V.edit_video(body, b2, post, resolve, tmp, crf=crf)
        body = b2

    if tl.audio:
        from .audio_ops import mix

        music = tmp(".m4a")
        mix([a.model_dump() for a in tl.audio], music, resolve, duration=total)
        mode = "mix" if tl.keep_clip_audio and probe(body).get("has_audio") else "replace"
        V.add_audio(body, music, out, mode=mode, duck=tl.duck_music)
    else:
        import shutil

        shutil.copyfile(body, out)
    return {"duration": round(total, 3), "clips": len(tl.clips)}
