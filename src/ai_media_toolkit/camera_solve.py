"""3D camera tracking (a camera solve, like After Effects' 3D Camera Tracker or Blender's motion tracking).

From an ordinary video it works out where the camera was and which way it pointed in every frame, plus a
cloud of 3D points on the scene, so 3D objects, text or titles added in Blender (or any 3D app) stay stuck to
the real world as the camera moves.

How it works:
1. Hundreds of corner points are found and followed frame to frame (pyramidal Lucas-Kanade optical flow,
   checked forwards and backwards so slipping points are dropped).
2. Two frames far enough apart give the first camera move (essential matrix with RANSAC), and the points
   seen in both are placed in 3D.
3. Every other frame's camera is solved from the 3D points it sees (camera resection), new points are added
   as they appear, and cameras and points are refined together until the reprojection error settles.
4. If the camera only turned on a tripod (no sideways movement), a rotation-only solve is used instead.
5. The biggest flat surface (usually the floor) becomes the ground plane, so the result arrives upright.

The lens is worked out from the footage unless you give it (focal_mm with sensor_mm, or fov). Scale is
unknown from video alone, so camera_height (metres above the ground plane) sets it.

Outputs: a JSON file with every frame's camera, a Blender script that builds the animated camera (with the
footage as its background) and the point cloud, and the solve error in pixels (under 1 is good).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import tracking as TR
from .core import MediaError, probe

WORK_WIDTH = 960
WIN = 7  # half window for optical flow


# ------------------------------------------------------------------ optical flow tracks

def _blur(a: np.ndarray) -> np.ndarray:
    k = np.array([1, 4, 6, 4, 1], np.float32) / 16
    p = np.pad(a, ((0, 0), (2, 2)), mode="edge")
    a = sum(k[i] * p[:, i:i + a.shape[1]] for i in range(5))
    p = np.pad(a, ((2, 2), (0, 0)), mode="edge")
    return sum(k[i] * p[i:i + a.shape[0]] for i in range(5)).astype(np.float32)


def _pyramid(img: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(levels - 1):
        b = _blur(pyr[-1])
        pyr.append(b[::2, ::2].copy())
    return pyr


def _grad(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
    gy[1:-1] = (img[2:] - img[:-2]) * 0.5
    return gx, gy


def _sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img.shape
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    flat = img.ravel()
    i = y0 * w + x0
    return ((flat[i] * (1 - fx) + flat[i + 1] * fx) * (1 - fy)
            + (flat[i + w] * (1 - fx) + flat[i + w + 1] * fx) * fy)


_OFF = np.mgrid[-WIN:WIN + 1, -WIN:WIN + 1].reshape(2, -1).astype(np.float32)


def _lk(prev: list[np.ndarray], grads: list[tuple[np.ndarray, np.ndarray]], nxt: list[np.ndarray],
        pts: np.ndarray, iters: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Track pts (N,2) from prev to nxt pyramids. Returns new points and a per-point ok flag."""
    n = len(pts)
    d = np.zeros((n, 2), np.float32)
    ok = np.ones(n, bool)
    for lvl in range(len(prev) - 1, -1, -1):
        s = 2.0 ** lvl
        p = pts / s
        X = p[:, 0, None] + _OFF[1][None]
        Y = p[:, 1, None] + _OFF[0][None]
        T = _sample(prev[lvl], X, Y)
        gx = _sample(grads[lvl][0], X, Y)
        gy = _sample(grads[lvl][1], X, Y)
        a, b, c = (gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)
        det = a * c - b * b
        tr = a + c
        mineig = (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0))) / 2 / _OFF.shape[1]
        if lvl == 0:
            ok &= mineig > 2e-6
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        for _ in range(iters):
            I2 = _sample(nxt[lvl], X + d[:, 0, None], Y + d[:, 1, None])
            diff = T - I2
            bx = (diff * gx).sum(1)
            by = (diff * gy).sum(1)
            dx = (c * bx - b * by) / det
            dy = (a * by - b * bx) / det
            d[:, 0] += dx
            d[:, 1] += dy
            if np.max(np.abs(dx) + np.abs(dy)) < 0.01:
                break
        if lvl > 0:
            d *= 2
    new = pts + d
    h, w = prev[0].shape
    ok &= (new[:, 0] >= WIN) & (new[:, 0] < w - WIN - 1) & (new[:, 1] >= WIN) & (new[:, 1] < h - WIN - 1)
    return new, ok


def _corners(img: np.ndarray, mask_pts: np.ndarray, want: int, cell: int) -> np.ndarray:
    """Shi-Tomasi corners, at most one per grid cell, skipping cells near existing points."""
    gx, gy = _grad(img)
    sxx, sxy, syy = _blur(_blur(gx * gx)), _blur(_blur(gx * gy)), _blur(_blur(gy * gy))
    tr = sxx + syy
    score = (tr - np.sqrt(np.maximum((sxx - syy) ** 2 + 4 * sxy * sxy, 0))) / 2
    h, w = img.shape
    m = WIN + 2
    score[:m] = score[-m:] = 0
    score[:, :m] = score[:, -m:] = 0
    thr = max(1e-4, float(np.percentile(score, 90)) * 0.3)
    gh, gw = h // cell, w // cell
    sc = score[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    best = sc.argmax(-1)
    val = sc.max(-1)
    taken = np.zeros((gh, gw), bool)
    if len(mask_pts):
        cx = np.clip((mask_pts[:, 0] // cell).astype(int), 0, gw - 1)
        cy = np.clip((mask_pts[:, 1] // cell).astype(int), 0, gh - 1)
        taken[cy, cx] = True
    ys, xs = np.nonzero((val > thr) & ~taken)
    order = np.argsort(-val[ys, xs])[:want]
    ys, xs = ys[order], xs[order]
    b = best[ys, xs]
    return np.stack([xs * cell + b % cell, ys * cell + b // cell], 1).astype(np.float32)


def track_points(src: Path, info: dict, *, start: float = 0.0, end: Optional[float] = None,
                 max_points: int = 500, every: int = 1) -> dict[str, Any]:
    W, H = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 30) or 30.0
    sw = min(W, WORK_WIDTH)
    k = (sw - sw % 2) / W
    cell = max(12, int(round(math.sqrt((sw * sw * H / W) / max_points))))
    tracks: dict[int, dict[int, tuple[float, float]]] = {}
    ids = np.zeros(0, int)
    pts = np.zeros((0, 2), np.float32)
    prev = grads = None
    nid = 0
    f = -1
    for idx, frame in enumerate(TR.read_frames(src, W, H, start=start, end=end, fps=fps, gray=True, scale_width=sw)):
        if idx % every:
            continue
        f += 1
        img = frame.astype(np.float32) / 255
        pyr = _pyramid(img)
        cur_grads = [_grad(p) for p in pyr]
        if prev is not None and len(pts):
            new, ok = _lk(prev, grads, pyr, pts)
            back, ok2 = _lk(pyr, cur_grads, prev, new)
            ok &= ok2 & (np.linalg.norm(back - pts, axis=1) < 0.8)
            pts, ids = new[ok], ids[ok]
        if f == 0 or (f % 4 == 0 and len(pts) < max_points * 0.8) or len(pts) < max_points * 0.4:
            add = _corners(img, pts, max_points - len(pts), cell)
            pts = np.concatenate([pts, add])
            ids = np.concatenate([ids, np.arange(nid, nid + len(add))])
            nid += len(add)
        for i, (x, y) in zip(ids, pts):
            tracks.setdefault(int(i), {})[f] = (float(x) / k, float(y) / k)
        prev, grads = pyr, cur_grads
    if f < 2:
        raise MediaError("The clip is too short to track; it needs at least 3 frames.")
    tracks = {i: t for i, t in tracks.items() if len(t) >= 3}
    return {"tracks": tracks, "frames": f + 1, "fps": fps / every, "width": W, "height": H}


# ------------------------------------------------------------------ geometry

def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    k = w / th
    K = _skew(k)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _essential(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    A = np.stack([x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0], x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1],
                  x2[:, 1], x1[:, 0], x1[:, 1], np.ones(len(x1))], 1)
    E = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(E)
    return U @ np.diag([1, 1, 0]) @ Vt


def _sampson(E: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    h1 = np.c_[x1, np.ones(len(x1))]
    h2 = np.c_[x2, np.ones(len(x2))]
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = (h2 * Ex1).sum(1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


def _ransac_E(x1, x2, thr, rng, iters=600):
    best, best_in = None, np.zeros(len(x1), bool)
    n = len(x1)
    for _ in range(iters):
        s = rng.choice(n, 8, replace=False)
        E = _essential(x1[s], x2[s])
        inl = _sampson(E, x1, x2) < thr * thr
        if inl.sum() > best_in.sum():
            best, best_in = E, inl
    if best is not None and best_in.sum() >= 8:
        best = _essential(x1[best_in], x2[best_in])
        best_in = _sampson(best, x1, x2) < thr * thr
    return best, best_in


def triangulate(P: list[np.ndarray], obs: list[np.ndarray]) -> np.ndarray:
    """Linear triangulation. P: list of 3x4 (normalized), obs: list of (N,2) normalized, same points."""
    rows = []
    for Pk, xk in zip(P, obs):
        rows.append(xk[:, 0, None] * Pk[2][None] - Pk[0][None])
        rows.append(xk[:, 1, None] * Pk[2][None] - Pk[1][None])
    A = np.stack(rows, 1)  # (N, 2k, 4)
    X = np.linalg.svd(A)[2][:, -1]
    return X[:, :3] / np.where(np.abs(X[:, 3:]) < 1e-12, 1e-12, X[:, 3:])


def _project(R, t, X):
    Xc = X @ R.T + t
    return Xc[:, :2] / Xc[:, 2:3], Xc[:, 2]


def _pose_from_E(E, x1, x2):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    Wm = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    best = None
    for R in (U @ Wm @ Vt, U @ Wm.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate([np.c_[np.eye(3), np.zeros(3)], np.c_[R, t]], [x1, x2])
            z1 = X[:, 2]
            z2 = (X @ R.T + t)[:, 2]
            good = int(((z1 > 0) & (z2 > 0)).sum())
            if best is None or good > best[0]:
                best = (good, R, t)
    return best[1], best[2]


def refine_pose(R, t, X, x, iters=10, huber=2.0):
    """Gauss-Newton camera pose from 3D points X and their normalized image positions x (robust)."""
    for _ in range(iters):
        Xc = X @ R.T + t
        z = np.maximum(Xc[:, 2], 1e-6)
        u = Xc[:, 0] / z
        v = Xc[:, 1] / z
        r = np.r_[u - x[:, 0], v - x[:, 1]]
        n = len(X)
        a = np.abs(r)
        w = np.where(a < huber, 1.0, huber / np.maximum(a, 1e-12))
        du = np.stack([1 / z, np.zeros(n), -Xc[:, 0] / z ** 2], 1)
        dv = np.stack([np.zeros(n), 1 / z, -Xc[:, 1] / z ** 2], 1)
        RX = X @ R.T
        sk = np.zeros((n, 3, 3))
        sk[:, 0, 1], sk[:, 0, 2] = RX[:, 2], -RX[:, 1]
        sk[:, 1, 0], sk[:, 1, 2] = -RX[:, 2], RX[:, 0]
        sk[:, 2, 0], sk[:, 2, 1] = RX[:, 1], -RX[:, 0]
        Ju = np.c_[np.einsum("ni,nij->nj", du, sk), du]
        Jv = np.c_[np.einsum("ni,nij->nj", dv, sk), dv]
        J = np.r_[Ju, Jv]
        JW = J * w[:, None]
        Hm = JW.T @ J
        Hm = Hm + (1e-6 * np.trace(Hm) / 6 + 1e-12) * np.eye(6)
        if not np.all(np.isfinite(Hm)) or not np.all(np.isfinite(r)):
            break
        try:
            step = -np.linalg.solve(Hm, JW.T @ r)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        R = _rodrigues(step[:3]) @ R
        t = t + step[3:]
        if np.abs(step).max() < 1e-9:
            break
    return R, t


# ------------------------------------------------------------------ the solve

class Solve:
    def __init__(self, tr: dict[str, Any], focal_px: float):
        self.f = focal_px
        self.cx = tr["width"] / 2
        self.cy = tr["height"] / 2
        self.n = tr["frames"]
        self.tracks = tr["tracks"]
        self.ids = sorted(self.tracks)
        self.obs: dict[int, dict[int, np.ndarray]] = {}
        for i, t in self.tracks.items():
            for fr, (x, y) in t.items():
                self.obs.setdefault(fr, {})[i] = np.array([(x - self.cx) / focal_px, (y - self.cy) / focal_px])
        self.R: dict[int, np.ndarray] = {}
        self.t: dict[int, np.ndarray] = {}
        self.X: dict[int, np.ndarray] = {}
        self.rotation_only = False
        self.keep_px = 4.0

    def _common(self, a: int, b: int) -> tuple[list[int], np.ndarray, np.ndarray]:
        oa, ob = self.obs.get(a, {}), self.obs.get(b, {})
        ids = [i for i in oa if i in ob]
        if not ids:
            return [], np.zeros((0, 2)), np.zeros((0, 2))
        return ids, np.array([oa[i] for i in ids]), np.array([ob[i] for i in ids])

    def initialise(self, rng) -> None:
        thr = 1.5 / self.f
        best = None
        for b in range(2, self.n):
            ids, x1, x2 = self._common(0, b)
            if len(ids) < 40:
                break
            par = float(np.median(np.linalg.norm(x2 - x1, axis=1)))
            if best is None or par > best[1]:
                best = (b, par)
            if par * self.f > 0.05 * 2 * self.cx:  # moved a twentieth of the frame: enough
                break
        if best is None:
            raise MediaError("Too few points could be followed through the shot to solve the camera. "
                             "It needs detail in the scene (not a plain wall or sky) and not too much blur.")
        b = best[0]
        ids, x1, x2 = self._common(0, b)
        E, inl = _ransac_E(x1, x2, thr, rng)
        # rotation only? compare with a pure rotation fit
        Rr = _kabsch(_bear(x1), _bear(x2))
        rot_err = np.linalg.norm(_unbear(_bear(x1) @ Rr.T) - x2, axis=1)
        rot_inl = rot_err < 2.0 / self.f
        if E is None or inl.sum() < 15 or rot_inl.sum() >= 0.9 * inl.sum() or best[1] * self.f < 4:
            self.rotation_only = True
            return
        R, t = _pose_from_E(E, x1[inl], x2[inl])
        self.R[0], self.t[0] = np.eye(3), np.zeros(3)
        self.R[b], self.t[b] = R, t
        sel = [i for i, k in zip(ids, inl) if k]
        X = triangulate([np.c_[np.eye(3), np.zeros(3)], np.c_[R, t]],
                        [np.array([self.obs[0][i] for i in sel]), np.array([self.obs[b][i] for i in sel])])
        self._keep_points(sel, X, [0, b])
        self.first_pair = (0, b)

    def _keep_points(self, ids, X, frames) -> None:
        for i, p in zip(ids, X):
            ok = True
            for fr in frames:
                if i not in self.obs.get(fr, {}):
                    continue
                uv, z = _project(self.R[fr], self.t[fr], p[None])
                if z[0] <= 0 or np.linalg.norm(uv[0] - self.obs[fr][i]) * self.f > self.keep_px:
                    ok = False
                    break
            if ok and np.all(np.isfinite(p)):
                self.X[i] = p

    def _resect(self, fr: int, guess: int) -> bool:
        ob = self.obs.get(fr, {})
        ids = [i for i in ob if i in self.X]
        if len(ids) < 12:
            return False
        X = np.array([self.X[i] for i in ids])
        x = np.array([ob[i] for i in ids])
        R, t = refine_pose(self.R[guess].copy(), self.t[guess].copy(), X, x, iters=15, huber=2.0 / self.f)
        uv, z = _project(R, t, X)
        err = np.linalg.norm(uv - x, axis=1) * self.f
        good = (err < max(3.0, 3 * float(np.median(err)))) & (z > 0)
        if good.sum() < 10:
            return False
        R, t = refine_pose(R, t, X[good], x[good], iters=8, huber=1.0 / self.f)
        self.R[fr], self.t[fr] = R, t
        return True

    def _triangulate_new(self, fr: int) -> None:
        ob = self.obs.get(fr, {})
        posed = sorted(self.R)
        new = [i for i in ob if i not in self.X]
        if not new:
            return
        C_fr = -self.R[fr].T @ self.t[fr]
        groups: dict[int, list[int]] = {}
        for i in new:
            seen = [g for g in posed if g != fr and i in self.obs.get(g, {})]
            if not seen:
                continue
            g = max(seen, key=lambda q: np.linalg.norm(-self.R[q].T @ self.t[q] - C_fr))
            groups.setdefault(g, []).append(i)
        for g, ids in groups.items():
            C_g = -self.R[g].T @ self.t[g]
            base = np.linalg.norm(C_g - C_fr)
            if base < 1e-6:
                continue
            X = triangulate([np.c_[self.R[g], self.t[g]], np.c_[self.R[fr], self.t[fr]]],
                            [np.array([self.obs[g][i] for i in ids]), np.array([ob[i] for i in ids])])
            depth = np.linalg.norm(X - C_fr, axis=1)
            angle_ok = base / np.maximum(depth, 1e-9) > math.radians(1.0)
            self._keep_points([i for i, k in zip(ids, angle_ok) if k], X[angle_ok], [g, fr])

    def run(self, rng) -> None:
        self.initialise(rng)
        if self.rotation_only:
            self._solve_rotation()
            return
        a, b = self.first_pair
        for fr in range(1, self.n):
            if fr in self.R:
                self._triangulate_new(fr)
                continue
            prev = max(g for g in self.R if g < fr)
            if not self._resect(fr, prev):
                raise MediaError(f"The camera solve lost track at frame {fr} (too few points still in view). "
                                 "Try a shorter section, or a shot with more detail and less motion blur.")
            self._triangulate_new(fr)
            if fr % 10 == 0:
                self.refine(2)
        self.refine(6)

    def refine(self, rounds: int) -> None:
        """Alternate: re-solve every camera from fixed points, then re-place every point from fixed cameras."""
        for _ in range(rounds):
            for fr in sorted(self.R):
                if fr == 0:
                    continue
                ob = self.obs[fr]
                ids = [i for i in ob if i in self.X]
                if len(ids) >= 8:
                    X = np.array([self.X[i] for i in ids])
                    x = np.array([ob[i] for i in ids])
                    self.R[fr], self.t[fr] = refine_pose(self.R[fr], self.t[fr], X, x, iters=4, huber=1.5 / self.f)
            for i in list(self.X):
                frs = [fr for fr in self.tracks[i] if fr in self.R]
                if len(frs) < 2:
                    continue
                P = [np.c_[self.R[fr], self.t[fr]] for fr in frs]
                X = triangulate(P, [self.obs[fr][i][None] for fr in frs])[0]
                errs = [np.linalg.norm(_project(self.R[fr], self.t[fr], X[None])[0][0] - self.obs[fr][i]) * self.f
                        for fr in frs]
                if max(errs) > 6 or not np.all(np.isfinite(X)):
                    del self.X[i]
                else:
                    self.X[i] = X

    def _solve_rotation(self) -> None:
        self.R[0], self.t[0] = np.eye(3), np.zeros(3)
        for fr in range(1, self.n):
            ids, x1, x2 = self._common(fr - 1, fr)
            if len(ids) < 6:
                raise MediaError(f"The camera solve lost track at frame {fr}.")
            b1, b2 = _bear(x1), _bear(x2)
            Rr = _kabsch(b1, b2)
            err = np.linalg.norm(_unbear(b1 @ Rr.T) - x2, axis=1)
            keep = err < max(2.0 / self.f, np.median(err) * 3)
            Rr = _kabsch(b1[keep], b2[keep])
            self.R[fr] = Rr @ self.R[fr - 1]
            self.t[fr] = np.zeros(3)
        # points on a sphere at distance 10 along their first bearing
        for i, t in self.tracks.items():
            fr = min(t)
            if fr in self.R:
                self.X[i] = self.R[fr].T @ _bear(self.obs[fr][i][None])[0] * 10

    def error(self) -> tuple[float, float]:
        errs = []
        for fr, ob in self.obs.items():
            if fr not in self.R:
                continue
            ids = [i for i in ob if i in self.X]
            if not ids:
                continue
            X = np.array([self.X[i] for i in ids])
            uv, _ = _project(self.R[fr], self.t[fr], X)
            errs.append(np.linalg.norm(uv - np.array([ob[i] for i in ids]), axis=1) * self.f)
        if not errs:
            return float("inf"), float("inf")
        e = np.concatenate(errs)
        return float(np.sqrt(np.mean(np.minimum(e, 10) ** 2))), float(np.median(e))


def _bear(x: np.ndarray) -> np.ndarray:
    b = np.c_[x, np.ones(len(x))]
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def _unbear(b: np.ndarray) -> np.ndarray:
    return b[:, :2] / np.maximum(b[:, 2:3], 1e-9)


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R with b ~ a @ R.T."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


# ------------------------------------------------------------------ world alignment and export

def _ground(points: np.ndarray, cams: np.ndarray, rng) -> Optional[tuple[np.ndarray, float, np.ndarray]]:
    """Biggest plane among the points: (normal pointing towards the cameras, offset, inlier mask)."""
    if len(points) < 20:
        return None
    scale = float(np.median(np.linalg.norm(points - np.median(points, 0), axis=1))) or 1.0
    thr = 0.02 * scale
    best = None
    for _ in range(400):
        s = points[rng.choice(len(points), 3, replace=False)]
        nrm = np.cross(s[1] - s[0], s[2] - s[0])
        L = np.linalg.norm(nrm)
        if L < 1e-12:
            continue
        nrm /= L
        d = -nrm @ s[0]
        inl = np.abs(points @ nrm + d) < thr
        if best is None or inl.sum() > best[2].sum():
            best = (nrm, d, inl)
    if best is None or best[2].sum() < max(15, 0.2 * len(points)):
        return None
    P = points[best[2]]
    c = P.mean(0)
    nrm = np.linalg.svd(P - c)[2][-1]
    d = -nrm @ c
    if np.median(cams @ nrm + d) < 0:
        nrm, d = -nrm, -d
    return nrm, d, np.abs(points @ nrm + d) < thr


def to_world(s: Solve, camera_height: float, rng) -> dict[str, Any]:
    """Camera poses and points in a Z-up world (Blender's), ground plane at Z=0 when one is found."""
    frames = sorted(s.R)
    C = np.array([-s.R[f].T @ s.t[f] for f in frames])
    ids = sorted(s.X)
    P = np.array([s.X[i] for i in ids]) if ids else np.zeros((0, 3))
    # camera-to-world rotations (computer vision camera: x right, y down, z forward)
    Rcw = [s.R[f].T for f in frames]
    g = None if s.rotation_only else _ground(P, C, rng)
    if g is not None:
        nrm, d, inl = g
        # world Z = plane normal; world X = the first camera's right vector, made flat
        x0 = Rcw[0][:, 0] - (Rcw[0][:, 0] @ nrm) * nrm
        x0 /= np.linalg.norm(x0)
        A = np.stack([x0, np.cross(nrm, x0), nrm])  # rows: world axes in solve coordinates
        origin = -d * nrm  # a point on the plane
        h0 = float(C[0] @ nrm + d)
        k = camera_height / h0 if h0 > 1e-9 else 1.0
        ground = {"found": True, "points_on_plane": int(inl.sum())}
    else:
        # no plane: start level with the first camera, Z up = the first camera's "up"
        up = -Rcw[0][:, 1]
        x0 = Rcw[0][:, 0]
        A = np.stack([x0, np.cross(up, x0), up])
        origin = C[0] - up * 1.0
        spread = float(np.median(np.linalg.norm(P - C[0], axis=1))) if len(P) else 1.0
        k = (camera_height / 1.0) if s.rotation_only else 10.0 / max(spread, 1e-9) * (camera_height / 1.6)
        ground = {"found": False}
    Cw = (C - origin) @ A.T * k
    Pw = (P - origin) @ A.T * k if len(P) else P
    flip = np.diag([1.0, -1.0, -1.0])  # CV camera axes -> Blender camera axes (looks down -Z, Y up)
    out_frames = []
    for i, f in enumerate(frames):
        Rb = A @ Rcw[i] @ flip
        out_frames.append({"frame": f, "position": [round(float(v), 5) for v in Cw[i]],
                           "quaternion_wxyz": [round(float(v), 6) for v in _quat(Rb)]})
    return {"frames": out_frames, "points": Pw, "ground": ground}


def _quat(R: np.ndarray) -> list[float]:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return list(q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1))


BLENDER = '''# Camera solve from the AI Media Toolkit. In Blender: Scripting tab > Open this file > Run Script.
import bpy, json, os
from mathutils import Quaternion

DATA = json.loads(r"""{data}""")
FOOTAGE = r"""{footage}"""

scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = DATA["width"], DATA["height"]
scene.render.fps = round(DATA["fps"])
EVERY = DATA.get("every", 1)
scene.frame_start, scene.frame_end = 1, DATA["frames"][-1]["frame"] * EVERY + 1
cam_data = bpy.data.cameras.new("Solved Camera")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = DATA["sensor_mm"]
cam_data.lens = DATA["focal_mm"]
cam = bpy.data.objects.new("Solved Camera", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam.rotation_mode = "QUATERNION"
for i, f in enumerate(DATA["frames"]):
    cam.location = f["position"]
    cam.rotation_quaternion = Quaternion(f["quaternion_wxyz"])
    cam.keyframe_insert("location", frame=f["frame"] * EVERY + 1)
    cam.keyframe_insert("rotation_quaternion", frame=f["frame"] * EVERY + 1)
if os.path.exists(FOOTAGE):
    clip = bpy.data.movieclips.load(FOOTAGE)
    cam_data.show_background_images = True
    bg = cam_data.background_images.new()
    bg.source = "MOVIE_CLIP"
    bg.clip = clip
    bg.frame_method = "FIT"
    clip.frame_offset = round(DATA.get("start", 0) * DATA["fps"])
if DATA["points"]:
    mesh = bpy.data.meshes.new("Track Points")
    mesh.from_pydata([tuple(p) for p in DATA["points"]], [], [])
    pts = bpy.data.objects.new("Track Points", mesh)
    scene.collection.objects.link(pts)
print("Solved camera added:", len(DATA["frames"]), "frames")
'''


def _thin(tr: dict[str, Any]) -> dict[str, Any]:
    """Every other frame of a tracking result, renumbered."""
    tracks = {}
    for i, t in tr["tracks"].items():
        k = {fr // 2: p for fr, p in t.items() if fr % 2 == 0}
        if len(k) >= 2:
            tracks[i] = k
    return {**tr, "tracks": tracks, "frames": (tr["frames"] + 1) // 2, "fps": tr["fps"] / 2}


def solve(src: Path, *, start: float = 0.0, end: Optional[float] = None, focal_mm: Optional[float] = None,
          sensor_mm: float = 36.0, fov: Optional[float] = None, camera_height: float = 1.6,
          max_points: int = 500, max_frames: int = 150, seed: int = 0) -> dict[str, Any]:
    info = probe(src)
    if not info.get("has_video"):
        raise MediaError(f"{src.name} has no picture to track.")
    if not 0.05 <= camera_height <= 1000:
        raise MediaError("camera_height is in metres, between 0.05 and 1000.")
    W = int(info["width"])
    if not 20 <= max_frames <= 2000 or not 50 <= max_points <= 3000:
        raise MediaError("max_frames must be 20-2000 and max_points 50-3000.")
    fps = float(info.get("fps") or 30) or 30.0
    dur = float(info.get("duration") or 0)
    span = max(0.0, (min(end, dur) if end is not None and dur else (end if end is not None else dur)) - start)
    every = max(1, math.ceil(span * fps / max_frames)) if span else 1
    rng = np.random.default_rng(seed)

    def focal_from_fov(deg: float) -> float:
        return (W / 2) / math.tan(math.radians(deg) / 2)

    if focal_mm is not None:
        if not 4 <= focal_mm <= 1200 or not 1 <= sensor_mm <= 100:
            raise MediaError("focal_mm must be 4-1200 and sensor_mm 1-100 (36 for full frame).")
        candidates = [focal_mm / sensor_mm * W]
    elif fov is not None:
        if not 5 <= fov <= 150:
            raise MediaError("fov is the horizontal field of view in degrees, between 5 and 150.")
        candidates = [focal_from_fov(fov)]
    else:  # try a range of lenses and keep the one that explains the footage best
        candidates = [focal_from_fov(d) for d in (30, 40, 50, 60, 70, 80, 95)]
    tr = track_points(src, info, start=start, end=end, max_points=max_points, every=every)

    def attempt(t: dict[str, Any], fpx: float):
        sv = Solve(t, fpx)
        try:
            sv.run(np.random.default_rng(seed))
        except MediaError as e:
            return (float("inf"), fpx, None, e)
        return (sv.error()[0], fpx, sv, None)

    if len(candidates) == 1:
        fpx = candidates[0]
    else:
        # Try a range of lenses on every other frame (quicker), keep the one that explains
        # the footage best, then solve the whole shot once with it.
        thin = _thin(tr) if tr["frames"] >= 24 else tr
        results = [attempt(thin, f) for f in candidates]
        ok = sorted([r for r in results if r[2] is not None], key=lambda r: r[0])
        if not ok:
            raise results[0][3]
        if any(r[2].rotation_only for r in ok):
            # With the wrong lens a pan can be bent into a fake 3D move, but a real move
            # never looks like a pan, so if any lens explains it as a pan, it is a pan.
            ok = [r for r in ok if r[2].rotation_only]
        f0 = ok[0][1]
        for f in (f0 * 0.88, f0 * 1.12):  # refine around the best guess
            r = attempt(thin, f)
            if r[2] is not None and r[2].rotation_only == ok[0][2].rotation_only:
                ok.append(r)
        ok.sort(key=lambda r: r[0])
        best_err, fpx = ok[0][0], ok[0][1]
        # A short move pins the lens down only loosely, so stay with a typical 60 degree
        # lens unless another lens explains the footage clearly better.
        typical = [r for r in ok if abs(r[1] - focal_from_fov(60)) < 1e-6]
        if typical and typical[0][0] <= best_err * 2.5 + 0.1:
            fpx = typical[0][1]
    err, fpx, s, e = attempt(tr, fpx)
    if s is None:
        raise e
    world = to_world(s, camera_height, rng)
    rms, med = s.error()
    sensor = sensor_mm
    return {
        "width": W, "height": int(info["height"]), "fps": fps, "every": every, "start": start,
        "focal_px": round(fpx, 2), "focal_mm": round(fpx / W * sensor, 2), "sensor_mm": sensor,
        "fov_deg": round(math.degrees(2 * math.atan(W / 2 / fpx)), 2),
        "lens": "given" if len(candidates) == 1 else "estimated from the footage",
        "solve_error_px": round(rms, 3), "median_error_px": round(med, 3),
        "kind": "tripod pan (rotation only)" if s.rotation_only else "full 3D camera move",
        "frames": world["frames"], "points": world["points"], "ground": world["ground"],
        "tracks": len(tr["tracks"]), "points_3d": len(s.X),
    }


def write_outputs(res: dict[str, Any], json_out: Path, blend_out: Path, footage: Path) -> None:
    pts = res["points"]
    data = {k: v for k, v in res.items() if k != "points"}
    data["points"] = [[round(float(c), 4) for c in p] for p in pts]
    json_out.write_text(json.dumps(data, indent=1))
    blend_out.write_text(BLENDER.replace("{data}", json.dumps(data)).replace("{footage}", str(footage)))


__all__ = ["solve", "write_outputs", "track_points", "Solve", "triangulate", "refine_pose"]
