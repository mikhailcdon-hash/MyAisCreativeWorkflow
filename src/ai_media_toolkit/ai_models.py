"""Trained AI models for subject masks (background removal).

The weights are not stored in the repository. The first time a model is needed it is downloaded from
its official ONNX release (the rembg project's GitHub releases), checked against a SHA-256 checksum and
kept in a local cache, so later runs work offline. If the download is switched off or fails, the
toolkit falls back to the built-in colour-and-edge masks.

Models (all free to use, modify and redistribute):

- fast:     U^2-Net small ("u2netp"), 4.6 MB, Apache-2.0. Quick, softer edges.
- standard: IS-Net general use, 179 MB, Apache-2.0. Good all-rounder (the default).
- best:     BiRefNet (Swin-tiny), 224 MB, MIT. Sharpest hair and fine edges, slowest.

Settings (environment variables):

- AI_MEDIA_MODEL_DIR       where models are cached (default ~/.cache/ai-media-toolkit/models)
- AI_MEDIA_NO_DOWNLOAD=1   never download; use a model only if it is already in the cache
- AI_MEDIA_SUBJECT_MODEL   a model name (fast, standard, best) or the path of your own ONNX file
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .core import MediaError

_RELEASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_HALF = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: str
    sha256: str
    size: int
    side: int
    norm: tuple
    sigmoid: bool
    licence: str
    about: str

    @property
    def url(self) -> str:
        return _RELEASE + self.file


MODELS: dict[str, ModelSpec] = {
    "fast": ModelSpec("fast", "u2netp.onnx",
                      "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8", 4574861, 320,
                      _IMAGENET, False, "Apache-2.0",
                      "U^2-Net small (Qin et al. 2020), github.com/xuebinqin/U-2-Net"),
    "standard": ModelSpec("standard", "isnet-general-use.onnx",
                          "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a", 178648008,
                          1024, _HALF, False, "Apache-2.0",
                          "IS-Net / DIS (Qin et al. 2022), github.com/xuebinqin/DIS"),
    "best": ModelSpec("best", "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
                      "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333", 224005088, 1024,
                      _IMAGENET, True, "MIT",
                      "BiRefNet (Zheng et al. 2024), github.com/ZhengPeng7/BiRefNet"),
}
ALIASES = {"u2netp": "fast", "small": "fast", "isnet": "standard", "default": "standard",
           "birefnet": "best", "high": "best", "quality": "best"}
DEFAULT = "standard"

_LOCK = threading.Lock()
_SESSIONS: dict[str, object] = {}


def model_dir() -> Path:
    env = os.environ.get("AI_MEDIA_MODEL_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "ai-media-toolkit" / "models"


def downloads_allowed() -> bool:
    return os.environ.get("AI_MEDIA_NO_DOWNLOAD", "").strip().lower() not in ("1", "true", "yes", "on")


def spec(name: str) -> ModelSpec:
    key = ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in MODELS:
        raise MediaError(f"Unknown model '{name}'. Choose {', '.join(MODELS)}, or give the path of an ONNX file.")
    return MODELS[key]


def cached_path(s: ModelSpec) -> Path:
    return model_dir() / s.file


def is_cached(s: ModelSpec) -> bool:
    p = cached_path(s)
    return p.is_file() and p.stat().st_size == s.size


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(s: ModelSpec, *, progress: Optional[Callable[[int, int], None]] = None,
             opener: Callable = urllib.request.urlopen) -> Path:
    """Fetch a model into the cache and verify its checksum. Returns its path."""
    dest = cached_path(s)
    if is_cached(s):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        if is_cached(s):
            return dest
        fd, tmp = tempfile.mkstemp(prefix=s.file + ".", suffix=".part", dir=dest.parent)
        try:
            h = hashlib.sha256()
            got = 0
            req = urllib.request.Request(s.url, headers={"User-Agent": "ai-media-toolkit"})
            with opener(req, timeout=60) as r, os.fdopen(fd, "wb") as out:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    if progress:
                        progress(got, s.size)
            if h.hexdigest() != s.sha256:
                raise MediaError(f"Downloaded {s.file} failed its checksum, so it was thrown away.")
            shutil.move(tmp, dest)
        except MediaError:
            raise
        except Exception as e:  # network, disk
            raise MediaError(f"Could not download the {s.name} model ({e}).") from None
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return dest


def ensure(name: str, *, allow_download: Optional[bool] = None) -> Path:
    s = spec(name)
    if is_cached(s):
        return cached_path(s)
    if allow_download is None:
        allow_download = downloads_allowed()
    if not allow_download:
        raise MediaError(f"The {s.name} model isn't downloaded yet and downloads are switched off "
                         "(AI_MEDIA_NO_DOWNLOAD).")
    return download(s)


def status() -> dict:
    return {"folder": str(model_dir()), "downloads_allowed": downloads_allowed(), "default": DEFAULT,
            "models": [{"name": s.name, "file": s.file, "size_mb": round(s.size / 1e6, 1),
                        "licence": s.licence, "source": s.about, "downloaded": is_cached(s)}
                       for s in MODELS.values()]}


def providers() -> list[str]:
    """onnxruntime providers, fastest first: GPU/Apple Neural Engine when the installed build has them."""
    import onnxruntime as ort  # type: ignore

    have = ort.get_available_providers()
    order = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider",
             "DmlExecutionProvider", "ROCMExecutionProvider", "OpenVINOExecutionProvider",
             "CPUExecutionProvider"]
    if os.environ.get("AI_MEDIA_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        return ["CPUExecutionProvider"]
    return [p for p in order if p in have] + [p for p in have if p not in order]


def session(path: Path):
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError:
        raise MediaError("AI models need onnxruntime (pip install onnxruntime).") from None
    key = str(path)
    if key not in _SESSIONS:
        _SESSIONS.clear()  # keep one model in memory at a time; the big ones need several GB while running
        import gc

        gc.collect()
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False  # give memory back between frames instead of holding the peak
        try:
            _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=providers())
        except Exception:
            _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize(size, Image.BILINEAR), np.float32)


def run_matte(rgb: np.ndarray, path: Path, *, side: Optional[int] = None, norm=_IMAGENET,
              sigmoid: Optional[bool] = None) -> np.ndarray:
    """Run a salient-object / matting ONNX model and return an HxW mask in 0..1."""
    sess = session(path)
    inp = sess.get_inputs()[0]
    shape = inp.shape
    sh = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else (side or 320)
    sw = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else (side or sh)
    h, w = rgb.shape[:2]
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB").resize((sw, sh), Image.LANCZOS)
    x = np.asarray(im, np.float32) / 255
    x = (x - np.array(norm[0], np.float32)) / np.array(norm[1], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    out = np.asarray(sess.run(None, {inp.name: x})[0], np.float32)
    while out.ndim > 2:
        out = out[0]
    lo, hi = float(out.min()), float(out.max())
    if sigmoid or (sigmoid is None and (lo < -0.5 or hi > 1.5)):
        out = 1 / (1 + np.exp(-np.clip(out, -40, 40)))
    else:
        out = (out - lo) / max(1e-6, hi - lo)
    return np.clip(_resize(out, (w, h)), 0, 1)


def run_inpaint(rgb: np.ndarray, hole: np.ndarray, path: Path) -> np.ndarray:
    """Fill `hole` (HxW bool) in `rgb` (HxWx3 float 0-1) with an inpainting model in ONNX form that takes an
    image and a mask, like LaMa or MI-GAN exports (inputs: image [1,3,H,W] 0-1 and mask [1,1,H,W] 1 = fill;
    output [1,3,H,W] 0-1 or 0-255). Works on a crop around the hole and keeps everything else untouched."""
    sess = session(path)
    ins = sess.get_inputs()
    if len(ins) != 2:
        raise MediaError(f"{path.name} doesn't look like an inpainting model (it should take an image and a mask).")
    img_in = next((i for i in ins if "mask" not in i.name.lower()), ins[0])
    mask_in = next(i for i in ins if i is not img_in)
    H, W = hole.shape
    ys, xs = np.nonzero(hole)
    if not len(ys):
        return rgb
    hh, hw = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
    side = max(hh, hw) * 3 + 32  # the model needs plenty of picture around the hole to know what belongs there
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0, x0 = max(0, min(H - side, cy - side // 2)), max(0, min(W - side, cx - side // 2))
    y1, x1 = min(H, y0 + side), min(W, x0 + side)
    crop, cm = rgb[y0:y1, x0:x1].astype(np.float32), hole[y0:y1, x0:x1]
    ch, cw = cm.shape
    shape = list(img_in.shape)
    fixed = all(isinstance(d, int) and d > 0 for d in shape[2:4])
    if fixed:
        th, tw = int(shape[2]), int(shape[3])
    else:  # any size the model can take: multiples of 8, at most 1024 on the long side
        k = min(1.0, 1024 / max(ch, cw))
        th, tw = max(8, round(ch * k / 8) * 8), max(8, round(cw * k / 8) * 8)
    x = np.stack([_resize(crop[..., c], (tw, th)) for c in range(3)])[None]
    m = (_resize(cm.astype(np.float32), (tw, th)) > 0.01).astype(np.float32)[None, None]
    x = x * (1 - m)  # models are trained with the hole blanked out
    y = sess.run(None, {img_in.name: x.astype(np.float32), mask_in.name: m})[0]
    y = np.asarray(y, np.float32).reshape(-1, th, tw)[:3]
    if y.max() > 2.0:
        y = y / 255.0
    y = np.stack([_resize(y[c], (cw, ch)) for c in range(3)], -1)
    out = rgb.astype(np.float32).copy()
    out[y0:y1, x0:x1][cm] = np.clip(y[cm], 0, 1)
    return out


def subject(rgb: np.ndarray, name: str = DEFAULT, *, allow_download: Optional[bool] = None) -> np.ndarray:
    s = spec(name)
    path = ensure(s.name, allow_download=allow_download)
    return run_matte(rgb, path, side=s.side, norm=s.norm, sigmoid=s.sigmoid)


def best_available() -> Optional[str]:
    """The model to use for 'auto': the chosen/default one if cached or downloadable."""
    env = os.environ.get("AI_MEDIA_SUBJECT_MODEL", "").strip()
    want = DEFAULT
    if env and os.path.sep not in env and not env.lower().endswith(".onnx"):
        try:
            want = spec(env).name
        except MediaError:
            pass
    if is_cached(MODELS[want]) or downloads_allowed():
        return want
    for s in MODELS.values():
        if is_cached(s):
            return s.name
    return None


__all__ = ["MODELS", "ModelSpec", "spec", "ensure", "download", "status", "subject", "run_matte",
           "best_available", "providers", "model_dir"]
