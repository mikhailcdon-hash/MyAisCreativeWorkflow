"""3D camera tracking on rendered footage whose true camera path is known."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ai_media_toolkit import camera_solve as CS
from ai_media_toolkit.core import MediaError


def _render(path: Path, motion: str, W: int = 400, H: int = 224, n: int = 36, fov: float = 60.0) -> list[np.ndarray]:
    """A textured floor and back wall seen by a camera with a known path. Returns the true camera centres."""
    rng = np.random.default_rng(1)
    tex = rng.random((512, 512)).astype(np.float32)
    tex = CS._blur(CS._blur(tex))
    tex = (tex - tex.min()) / np.ptp(tex)
    f = (W / 2) / math.tan(math.radians(fov) / 2)
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(uu - W / 2) / f, (vv - H / 2) / f, np.ones_like(uu)], -1)
    centres, frames = [], []
    for i in range(n):
        a = i / (n - 1)
        if motion == "dolly":
            C = np.array([-0.8 + 1.6 * a, -0.1 * math.sin(a * 3), 1.2 * a])
            yaw, pitch = math.radians(-6 + 12 * a), math.radians(8)
        else:
            C, yaw, pitch = np.zeros(3), math.radians(-10 + 20 * a), math.radians(5)
        Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
        d = rays @ (Ry @ Rx).T
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(d[..., 1] > 1e-6, (1.5 - C[1]) / d[..., 1], np.inf)  # floor 1.5 below (y is down)
            tw = np.where(d[..., 2] > 1e-6, (8.0 - C[2]) / d[..., 2], np.inf)  # wall 8 ahead
        t = np.minimum(tg, tw)
        P = C + d * t[..., None]
        floor = tg < tw
        u = P[..., 0] * 15 + 256
        v = np.where(floor, P[..., 2], P[..., 1]) * 15 + 256
        val = CS._sample(tex, np.mod(u, 510), np.mod(v, 510)) * np.where(floor, 0.8, 1.0) + np.where(floor, 0.05, 0.1)
        frames.append(np.repeat(np.clip(val * 255, 0, 255).astype(np.uint8)[..., None], 3, -1))
        centres.append(C)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=b"".join(fr.tobytes() for fr in frames), check=True)
    return centres


def _path_error(res: dict, truth: list[np.ndarray]) -> float:
    """Camera path error after the best scale/rotation/shift, as a share of the distance travelled."""
    A = np.array([f["position"] for f in res["frames"]])
    B = np.array([truth[f["frame"]] for f in res["frames"]])
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum() * len(A)
    err = np.linalg.norm(s * a @ R.T - b, axis=1)
    return float(np.sqrt((err ** 2).mean()) / np.linalg.norm(B[-1] - B[0]))


@pytest.fixture(scope="module")
def dolly(ws):
    p = ws.project_dir / "inputs" / "cam_dolly.mp4"
    return p, _render(p, "dolly")


def test_dolly_shot_solves_the_camera_path(call, dolly):
    path, truth = dolly
    r = call("video_camera_track", input=f"inputs/{path.name}", fov=60)
    assert r["kind"] == "full 3D camera move"
    assert r["solve_error_px"] < 1.0 and r["quality"] == "good"
    js, py = (Path(o) for o in r["outputs"])
    data = json.loads(js.read_text())
    assert len(data["frames"]) >= 30 and len(data["points"]) > 100
    assert _path_error(data, truth) < 0.05
    # the ground was found and put at height 0, camera above it at the given height
    assert data["ground"]["found"]
    z = np.array([f["position"][2] for f in data["frames"]])
    assert z.mean() == pytest.approx(1.6, rel=0.25)
    script = py.read_text()
    assert "bpy.data.cameras.new" in script and "keyframe_insert" in script
    compile(script, str(py), "exec")  # a valid Python file for Blender


def test_lens_is_estimated_when_not_given(dolly):
    path, truth = dolly
    r = CS.solve(path)
    assert r["lens"] == "estimated from the footage"
    assert 35 <= r["fov_deg"] <= 85
    assert _path_error(r, truth) < 0.06


def test_tripod_pan_is_rotation_only(ws):
    p = ws.project_dir / "inputs" / "cam_pan.mp4"
    _render(p, "pan")
    r = CS.solve(p, fov=60)
    assert r["kind"] == "tripod pan (rotation only)"
    assert r["solve_error_px"] < 1.0
    # all camera positions the same, yaw sweeps about 20 degrees
    pos = np.array([f["position"] for f in r["frames"]])
    assert np.ptp(pos, 0).max() < 1e-6
    q0, q1 = np.array(r["frames"][0]["quaternion_wxyz"]), np.array(r["frames"][-1]["quaternion_wxyz"])
    angle = math.degrees(2 * math.acos(min(1.0, abs(float(q0 @ q1)))))
    assert angle == pytest.approx(20, abs=3)


def test_errors(call, ws):
    blank = ws.project_dir / "inputs" / "cam_blank.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=gray:s=320x180:r=24:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(blank)], check=True)
    with pytest.raises(MediaError, match="Too few points"):
        CS.solve(blank, fov=60)
    with pytest.raises(MediaError, match="camera_height"):
        CS.solve(blank, camera_height=0)
    with pytest.raises(MediaError, match="fov"):
        CS.solve(blank, fov=200)
    with pytest.raises(Exception, match="focal_mm"):
        call("video_camera_track", input="inputs/cam_blank.mp4", focal_mm=1)
