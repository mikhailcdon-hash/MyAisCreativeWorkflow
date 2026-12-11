"""Test fixtures: a throwaway workspace with generated sample media, and a helper that calls tools through MCP."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ai_media_toolkit.core import Workspace
from ai_media_toolkit.server import build_server


@pytest.fixture(autouse=True)
def _no_model_downloads(tmp_path_factory, monkeypatch):
    """Tests never download AI models; they use the built-in masks unless a test opts in."""
    monkeypatch.setenv("AI_MEDIA_NO_DOWNLOAD", "1")
    monkeypatch.setenv("AI_MEDIA_MODEL_DIR", str(tmp_path_factory.getbasetemp() / "no-models"))
    monkeypatch.delenv("AI_MEDIA_SUBJECT_MODEL", raising=False)


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def make_samples(inputs: Path) -> None:
    # photo-like image: gradient sky, ground, sun, on 1200x800
    w, h = 1200, 800
    yy = np.linspace(0, 1, h)[:, None, None]
    sky = (np.array([40, 90, 170]) * (1 - yy) + np.array([230, 160, 120]) * yy).astype(np.uint8)
    img = Image.fromarray(np.repeat(sky, w, 1), "RGB")
    d = ImageDraw.Draw(img)
    d.ellipse((800, 150, 950, 300), fill=(255, 220, 120))
    d.rectangle((0, 560, w, h), fill=(40, 70, 40))
    d.polygon([(100, 560), (350, 250), (600, 560)], fill=(70, 70, 90))
    img.save(inputs / "photo.jpg", quality=92)
    # product shot: red circle on plain white
    prod = Image.new("RGB", (600, 600), "white")
    ImageDraw.Draw(prod).ellipse((150, 150, 450, 450), fill=(200, 30, 40))
    prod.save(inputs / "product.png")
    # logo with transparency
    logo = Image.new("RGBA", (300, 120), (0, 0, 0, 0))
    ImageDraw.Draw(logo).rounded_rectangle((0, 0, 299, 119), 30, fill=(255, 255, 255, 220))
    ImageDraw.Draw(logo).text((40, 40), "LOGO", fill=(0, 0, 0, 255))
    logo.save(inputs / "logo.png")
    # a second photo
    Image.new("RGB", (800, 1000), (30, 120, 200)).save(inputs / "portrait.jpg")
    # videos with audio
    ff("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=4", "-f", "lavfi", "-i",
       "sine=frequency=440:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
       str(inputs / "clip1.mp4"))
    ff("-f", "lavfi", "-i", "mandelbrot=size=640x360:rate=30", "-f", "lavfi", "-i", "sine=frequency=660:duration=3",
       "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(inputs / "clip2.mp4"))
    # silent clip of a different size
    ff("-f", "lavfi", "-i", "smptebars=size=480x480:rate=25:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       str(inputs / "square_silent.mp4"))
    # green screen: green background with moving white box
    ff("-f", "lavfi", "-i", "color=c=0x00ff00:size=640x360:rate=30:duration=2", "-vf",
       "drawbox=x='50+100*t':y=100:w=120:h=160:color=white:t=fill", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       str(inputs / "greenscreen.mp4"))
    # music-ish: beeps every 0.5s
    ff("-f", "lavfi", "-i", "sine=frequency=220:duration=6", "-af",
       "volume='if(lt(mod(t,0.5),0.08),1,0.05)':eval=frame", str(inputs / "music.wav"))
    ff("-f", "lavfi", "-i", "sine=frequency=330:duration=2", str(inputs / "voice.wav"))
    # a .cube LUT (identity with a warm push)
    n = 9
    lines = ["LUT_3D_SIZE 9"]
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(f"{min(1, r / (n - 1) * 1.08):.4f} {g / (n - 1):.4f} {b / (n - 1) * 0.9:.4f}")
    (inputs / "warm.cube").write_text("\n".join(lines))
    (inputs / "subs.srt").write_text("1\n00:00:00,200 --> 00:00:01,500\nHello there\n\n2\n00:00:02,000 --> 00:00:03,500\nSecond line\n")


@pytest.fixture(scope="session")
def ws(tmp_path_factory) -> Workspace:
    w = Workspace(tmp_path_factory.mktemp("ws"))
    make_samples(w.project_dir / "inputs")
    return w


@pytest.fixture(scope="session")
def server(ws):
    return build_server(ws)


class Caller:
    def __init__(self, server):
        self.server = server

    def __call__(self, _tool: str, /, **args):
        res = asyncio.run(self.server.call_tool(_tool, args))
        sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        if sc is not None:
            return sc.get("result", sc) if set(sc) == {"result"} else sc
        content = getattr(res, "content", res)
        if isinstance(content, (list, tuple)) and content and getattr(content[0], "type", "") == "text":
            return json.loads(content[0].text)
        return content


@pytest.fixture(scope="session")
def call(server):
    return Caller(server)


def out_path(r) -> Path:
    p = Path(r["output"])
    assert p.exists() and p.stat().st_size > 0, r
    return p
