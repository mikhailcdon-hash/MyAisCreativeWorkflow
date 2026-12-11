"""Shared plumbing: errors, the workspace/project model, ffmpeg helpers, fonts.

Design rules (AI-first):
  * Every tool reads inputs and writes a NEW file. Inputs are never modified.
  * Relative paths resolve inside the current project folder.
  * Every operation is logged to the project's history.jsonl so an AI (or a
    person) can see exactly how an output was produced and reproduce it.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

HEIF_EXTS = {".heic", ".heif"}  # iPhone photos
RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".rw2", ".pef", ".srw",
            ".x3f", ".3fr", ".iiq", ".erf", ".kdc", ".mos", ".mrw", ".rwl"}  # camera RAW photos
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"} | HEIF_EXTS | RAW_EXTS
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


try:  # mcp >= 2: ToolError messages reach the model; other exceptions are hidden
    from mcp.server.mcpserver.exceptions import ToolError as _ErrorBase
except ImportError:  # pragma: no cover - mcp 1.x
    try:
        from mcp.server.fastmcp.exceptions import ToolError as _ErrorBase  # type: ignore[no-redef]
    except ImportError:
        _ErrorBase = Exception  # type: ignore[misc,assignment]


class MediaError(_ErrorBase):  # type: ignore[valid-type,misc]
    """An error with a message written for the AI caller: what went wrong and how to fix it."""


# --------------------------------------------------------------------------- workspace


def _default_root() -> Path:
    env = os.environ.get("AI_MEDIA_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / "AIMediaWorkspace").resolve()


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    cleaned = _SAFE_NAME.sub("-", name.strip()).strip("-.")
    return cleaned or "untitled"


class Workspace:
    """A root folder holding projects. Each project has inputs/, outputs/, tmp/ and history.jsonl."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root).expanduser().resolve() if root else _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.project = "default"
        self._ensure_project(self.project)

    # ---- projects
    @property
    def project_dir(self) -> Path:
        return self.root / "projects" / self.project

    @property
    def outputs_dir(self) -> Path:
        return self.project_dir / "outputs"

    @property
    def tmp_dir(self) -> Path:
        """Scratch space. Each tool call gets its own sub-folder (see call_scope), so calls running at the same
        time never delete each other's temporary files."""
        d = self.project_dir / "tmp"
        sub = _CALL_TMP.get()
        if sub:
            d = d / sub
        d.mkdir(parents=True, exist_ok=True)
        return d

    def call_scope(self):
        """Context manager for one tool call: a private tmp folder, removed afterwards."""
        ws = self

        class _Scope:
            def __enter__(self_inner):
                self_inner.token = _CALL_TMP.set(f"call-{os.getpid()}-{time.time_ns()}-{threading.get_ident()}")
                self_inner.dir = ws.project_dir / "tmp" / _CALL_TMP.get()
                return self_inner

            def __exit__(self_inner, *exc):
                shutil.rmtree(self_inner.dir, ignore_errors=True)
                _CALL_TMP.reset(self_inner.token)
                return False

        return _Scope()

    def _ensure_project(self, name: str) -> Path:
        d = self.root / "projects" / name
        for sub in ("inputs", "outputs", "tmp"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        return d

    def open_project(self, name: str) -> dict[str, Any]:
        name = safe_name(name)
        self._ensure_project(name)
        self.project = name
        return self.info()

    def list_projects(self) -> list[str]:
        base = self.root / "projects"
        return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []

    def info(self) -> dict[str, Any]:
        return {
            "workspace_root": str(self.root),
            "project": self.project,
            "project_dir": str(self.project_dir),
            "inputs_dir": str(self.project_dir / "inputs"),
            "outputs_dir": str(self.outputs_dir),
            "projects": self.list_projects(),
        }

    # ---- paths
    def resolve_input(self, path: str) -> Path:
        if not path:
            raise MediaError("No input path given.")
        p = Path(path).expanduser()
        candidates = [p] if p.is_absolute() else [
            self.project_dir / p,
            self.project_dir / "inputs" / p,
            self.outputs_dir / p,
            Path.cwd() / p,
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        hint = ""
        try:
            import difflib

            known = {}
            for sub in ("inputs", "outputs"):
                d = self.project_dir / sub
                if d.is_dir():
                    for f in d.rglob("*"):
                        if f.is_file() and len(known) < 2000:
                            known.setdefault(f.name, f"{sub}/{f.relative_to(d).as_posix()}")
            close = difflib.get_close_matches(p.name, list(known), n=3, cutoff=0.6)
            if close:
                hint = " Did you mean " + " or ".join(repr(known[c]) for c in close) + "?"
        except OSError:
            pass
        raise MediaError(
            f"Input not found: {path!r}.{hint} Relative paths are looked up in the project folder "
            f"({self.project_dir}), its inputs/ and outputs/. Use media_list to see available files."
        )

    def output_path(
        self,
        output: str | None,
        *,
        stem: str,
        op: str,
        ext: str,
        inputs: list[Path] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Pick where to write. Never returns an input path; never silently overwrites."""
        ext = ext if ext.startswith(".") else "." + ext
        if output:
            p = Path(output).expanduser()
            if not p.is_absolute():
                p = self.outputs_dir / p
            if not p.suffix:
                p = p.with_suffix(ext)
            p = p.resolve()
            if not self._output_allowed(p):
                raise MediaError(
                    f"Refusing to write outside the workspace: {p}. Give a relative output name, "
                    "or set AI_MEDIA_ALLOW_ANY_OUTPUT=1 to allow writing anywhere."
                )
        else:
            base = safe_name(f"{Path(stem).stem}.{op}")
            p = self.outputs_dir / f"{base}{ext}"
        if inputs and any(p == i.resolve() for i in inputs):
            raise MediaError("Output path is the same as an input. Tools never modify inputs; choose another name.")
        if p.exists() and not overwrite:
            n = 2
            while True:
                cand = p.with_name(f"{p.stem}-{n}{p.suffix}")
                if not cand.exists():
                    p = cand
                    break
                n += 1
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _output_allowed(self, p: Path) -> bool:
        if os.environ.get("AI_MEDIA_ALLOW_ANY_OUTPUT") == "1":
            return True
        try:
            p.relative_to(self.root)
            return True
        except ValueError:
            return False

    def tmp_file(self, suffix: str) -> Path:
        stamp = f"{time.time_ns()}"
        return self.tmp_dir / f"tmp-{stamp}{suffix}"

    def clean_tmp(self, older_than: float = 6 * 3600) -> None:
        """Remove scratch files left by earlier runs that crashed. Only old ones, because another server sharing
        this workspace may be working right now."""
        d = self.project_dir / "tmp"
        if not d.exists():
            return
        cutoff = time.time() - older_than
        for p in d.iterdir():
            try:
                if p.stat().st_mtime < cutoff:
                    shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            except OSError:
                pass

    # ---- history
    def log(self, tool: str, params: dict[str, Any], inputs: list[Path], outputs: list[Path]) -> None:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tool": tool,
            "params": _jsonable(params),
            "inputs": [str(p) for p in inputs],
            "outputs": [str(p) for p in outputs],
        }
        with self._lock, open(self.project_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        f = self.project_dir / "history.jsonl"
        if not f.exists():
            return []
        lines = f.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(line) for line in lines if line.strip()]

    def list_media(self, subdir: str = "") -> list[dict[str, Any]]:
        base = self.project_dir / subdir if subdir else self.project_dir
        out = []
        for p in sorted(base.rglob("*")):
            if p.is_file() and "tmp" not in p.relative_to(self.project_dir).parts and p.suffix.lower() in (
                IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS | {".json", ".srt", ".cube"}
            ):
                out.append({
                    "path": str(p.relative_to(self.project_dir)),
                    "kind": kind_of(p),
                    "bytes": p.stat().st_size,
                })
        return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, Path):
        return str(v)
    if hasattr(v, "model_dump"):
        return v.model_dump()
    return str(v)


def kind_of(p: Path) -> str:
    s = p.suffix.lower()
    if s in IMAGE_EXTS:
        return "image"
    if s in VIDEO_EXTS:
        return "video"
    if s in AUDIO_EXTS:
        return "audio"
    return "other"


# --------------------------------------------------------------------------- ffmpeg


@dataclass
class Tools:
    ffmpeg: str | None
    ffprobe: str | None


_CALL_TMP: contextvars.ContextVar[str] = contextvars.ContextVar("ai_media_call_tmp", default="")


def find_tools() -> Tools:
    return Tools(
        ffmpeg=os.environ.get("AI_MEDIA_FFMPEG") or shutil.which("ffmpeg"),
        ffprobe=os.environ.get("AI_MEDIA_FFPROBE") or shutil.which("ffprobe"),
    )


def _need(binary: str | None, name: str) -> str:
    if not binary:
        raise MediaError(
            f"{name} was not found. Install it (macOS: `brew install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`) "
            f"or set AI_MEDIA_FFMPEG / AI_MEDIA_FFPROBE to its path."
        )
    return binary


def run_ffmpeg(args: list[str], *, timeout: float = 1800, input_bytes: bytes | None = None) -> str:
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", *args]
    if input_bytes is not None:
        cmd.remove("-nostdin")
    try:
        res = subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffmpeg timed out after {timeout}s") from e
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "replace").strip().splitlines()[-12:]
        raise MediaError("ffmpeg failed:\n" + "\n".join(tail))
    return res.stderr.decode("utf-8", "replace")


def ffmpeg_capture(args: list[str], *, timeout: float = 600) -> str:
    """Run ffmpeg and return stderr even on success (used for analysis filters)."""
    exe = _need(find_tools().ffmpeg, "ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", *args]
    res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "replace").strip().splitlines()[-12:]
        raise MediaError("ffmpeg failed:\n" + "\n".join(tail))
    return res.stderr.decode("utf-8", "replace")


_FILTER_CACHE: set[str] | None = None


_ENCODER_CACHE: Optional[set[str]] = None


def ffmpeg_has_encoder(name: str) -> bool:
    global _ENCODER_CACHE
    if _ENCODER_CACHE is None:
        exe = find_tools().ffmpeg
        if not exe:
            return False
        out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        _ENCODER_CACHE = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 6:
                _ENCODER_CACHE.add(parts[1])
    return name in _ENCODER_CACHE


def ffmpeg_has_filter(name: str) -> bool:
    global _FILTER_CACHE
    if _FILTER_CACHE is None:
        exe = find_tools().ffmpeg
        if not exe:
            return False
        out = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        _FILTER_CACHE = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and len(parts[0]) == 3:
                _FILTER_CACHE.add(parts[1])
    return name in _FILTER_CACHE


def open_image(path: Path) -> Any:
    """Open a picture with Pillow, fully loaded. HEIC/HEIF (iPhone photos) open through pillow-heif when it is
    installed, else through macOS's built-in `sips` converter; anywhere else they get a clear message."""
    from PIL import Image

    path = Path(path)
    if path.suffix.lower() in HEIF_EXTS:
        try:
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
        except ImportError:
            sips = shutil.which("sips") if sys.platform == "darwin" else None
            if not sips:
                raise MediaError(f"{path.name} is a HEIC photo, which needs macOS or the pillow-heif package to "
                                 f"open here. Export it as JPG, or run: pip install pillow-heif") from None
            with tempfile.TemporaryDirectory(prefix="aimt-heic-") as tmp:
                out = Path(tmp) / (path.stem + ".png")
                res = subprocess.run([sips, "-s", "format", "png", str(path), "--out", str(out)],
                                     capture_output=True, text=True, timeout=120)
                if res.returncode != 0 or not out.exists():
                    raise MediaError(f"macOS couldn't convert {path.name}: {(res.stderr or res.stdout).strip()[-200:]}")
                with Image.open(out) as im:
                    im.load()
                    return im.copy()
    if path.suffix.lower() in RAW_EXTS:
        return open_raw(path)
    im = Image.open(path)
    im.load()
    return im


def _raw_cache_file(path: Path) -> Path:
    import hashlib

    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    folder = Path(tempfile.gettempdir()) / "ai-media-toolkit-raw"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}.tif"


def open_raw(path: Path) -> Any:
    """Develop a camera RAW photo (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...) into an RGB picture, with the
    camera's white balance. Uses rawpy (LibRaw) when installed, else macOS's built-in converter, else the
    dcraw / dcraw_emu command, else FFmpeg for DNG. The result is cached so later edits start instantly."""
    from PIL import Image

    cached = _raw_cache_file(path)
    if cached.exists():
        with Image.open(cached) as im:
            im.load()
            return im.copy()
    im = None
    errors: list[str] = []
    try:
        import rawpy  # type: ignore

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
        im = Image.fromarray(rgb, "RGB")
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001 - try the other decoders
        errors.append(f"rawpy: {e}")
    if im is None:
        with tempfile.TemporaryDirectory(prefix="aimt-raw-") as tmp:
            out = Path(tmp) / "developed.tif"
            attempts: list[list[str]] = []
            sips = shutil.which("sips") if sys.platform == "darwin" else None
            if sips:
                attempts.append([sips, "-s", "format", "tiff", str(path), "--out", str(out)])
            for name in ("dcraw_emu", "dcraw"):
                exe = shutil.which(name)
                if exe:
                    attempts.append([exe, "-w", "-T", "-c", str(path)])
            if path.suffix.lower() == ".dng" and find_tools().ffmpeg:
                attempts.append([find_tools().ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                                 "-frames:v", "1", "-pix_fmt", "rgb24", str(out)])
            for cmd in attempts:
                out.unlink(missing_ok=True)
                to_stdout = "-c" in cmd and "dcraw" in Path(cmd[0]).name
                try:
                    res = subprocess.run(cmd, capture_output=True, timeout=300)
                except (OSError, subprocess.TimeoutExpired) as e:
                    errors.append(f"{Path(cmd[0]).name}: {e}")
                    continue
                if to_stdout and res.returncode == 0 and res.stdout:
                    out.write_bytes(res.stdout)
                if res.returncode == 0 and out.exists() and out.stat().st_size > 0:
                    try:
                        with Image.open(out) as dev:
                            dev.load()
                            im = dev.convert("RGB")
                        break
                    except OSError as e:
                        errors.append(f"{Path(cmd[0]).name}: {e}")
                else:
                    errors.append(f"{Path(cmd[0]).name}: {(res.stderr or b'').decode('utf-8', 'replace').strip()[-160:]}")
    if im is None:
        detail = f" ({'; '.join(errors)})" if errors else ""
        raise MediaError(f"{path.name} is a camera RAW photo, and nothing here can develop it{detail}. On a Mac this "
                         f"works out of the box; elsewhere run: pip install rawpy (or export a JPG/TIFF from the camera app).")
    try:
        im.save(cached, compression=None)
    except OSError:
        pass
    return im


def probe(path: Path) -> dict[str, Any]:
    """Describe any media file: kind, size, duration, fps, codecs, audio info."""
    path = Path(path)
    info: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size, "kind": kind_of(path)}
    if info["kind"] == "image" and path.suffix.lower() != ".gif":
        im = open_image(path)
        info.update(width=im.width, height=im.height, mode=im.mode, format=im.format or path.suffix.lstrip(".").upper(),
                    has_alpha=im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info)
        return info
    exe = _need(find_tools().ffprobe, "ffprobe")
    res = subprocess.run(
        [exe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise MediaError(f"Could not read media file {path}: {res.stderr.strip()[-300:]}")
    data = json.loads(res.stdout or "{}")
    fmt = data.get("format", {})
    if fmt.get("duration"):
        info["duration"] = round(float(fmt["duration"]), 3)
    info["container"] = fmt.get("format_name")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v:
        info.update(width=v.get("width"), height=v.get("height"), video_codec=v.get("codec_name"),
                    pix_fmt=v.get("pix_fmt"))
        rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1"
        try:
            n, d = rate.split("/")
            info["fps"] = round(float(n) / float(d), 3) if float(d) else None
        except ValueError:
            info["fps"] = None
        if v.get("nb_frames"):
            info["frames"] = int(v["nb_frames"])
        trc = v.get("color_transfer")
        if trc in ("smpte2084", "arib-std-b67"):  # PQ (HDR10 / Dolby Vision) or HLG (iPhone HDR)
            info["hdr"] = "PQ" if trc == "smpte2084" else "HLG"
        rot = None
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = sd["rotation"]
        if rot is None and (v.get("tags") or {}).get("rotate"):  # older files keep it as a tag
            try:
                rot = -int(v["tags"]["rotate"])
            except ValueError:
                rot = None
        if rot:
            info["rotation"] = rot
            # Phones store portrait video sideways with a rotate flag. FFmpeg decodes it upright, so report the
            # size as it is shown; every crop, overlay and frame read is then in the right shape.
            if int(round(float(rot))) % 180 != 0 and info.get("width") and info.get("height"):
                info["stored_size"] = f"{info['width']}x{info['height']}"
                info["width"], info["height"] = info["height"], info["width"]
    if a:
        info.update(audio_codec=a.get("codec_name"), sample_rate=int(a.get("sample_rate", 0) or 0),
                    channels=a.get("channels"))
    info["has_video"] = v is not None and info["kind"] != "audio"
    info["has_audio"] = a is not None
    if info["kind"] == "other":
        info["kind"] = "video" if v is not None else ("audio" if a is not None else "other")
    return info


def summary(path: Path) -> dict[str, Any]:
    """Short description returned with every tool result so the AI sees what it made."""
    try:
        p = probe(path)
    except Exception as e:  # pragma: no cover - defensive
        return {"path": str(path), "error": str(e)}
    keep = ("path", "kind", "width", "height", "duration", "fps", "has_audio", "bytes")
    return {k: p[k] for k in keep if k in p}


# --------------------------------------------------------------------------- fonts

_FONT_DIRS = [
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
    str(Path.home() / "Library/Fonts"), "/usr/share/fonts", "/usr/local/share/fonts",
    str(Path.home() / ".fonts"), "C:/Windows/Fonts",
]
_DEFAULT_FONT_NAMES = ["Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf", "Inter-Regular.otf",
                       "LiberationSans-Regular.ttf", "FreeSans.ttf", "arial.ttf"]
_font_index: dict[str, str] | None = None


def _index_fonts() -> dict[str, str]:
    global _font_index
    if _font_index is None:
        _font_index = {}
        for d in _FONT_DIRS:
            if os.path.isdir(d):
                for root, _, files in os.walk(d):
                    for f in files:
                        if f.lower().endswith((".ttf", ".otf", ".ttc")):
                            _font_index.setdefault(f.lower(), os.path.join(root, f))
    return _font_index


def find_font(font: str | None = None, bold: bool = False) -> str | None:
    """Resolve a font by file path, file name, or family-name fragment ('Inter', 'DejaVu Sans Bold')."""
    if font and os.path.isfile(os.path.expanduser(font)):
        return os.path.expanduser(font)
    idx = _index_fonts()
    if font:
        key = font.lower().replace(" ", "")
        matches = [p for n, p in idx.items() if key in n.replace(" ", "").replace("-", "").replace("_", "")
                   or key in n.replace(" ", "")]
        if bold:
            bolds = [p for p in matches if "bold" in os.path.basename(p).lower()]
            matches = bolds or matches
        else:
            plain = [p for p in matches if not any(w in os.path.basename(p).lower()
                                                   for w in ("bold", "italic", "oblique", "light", "thin"))]
            matches = plain or matches
        if matches:
            return sorted(matches, key=len)[0]
    names = [n.replace("Regular", "Bold").replace(".ttf", "-Bold.ttf") if bold and "Regular" not in n else n
             for n in _DEFAULT_FONT_NAMES]
    for n in (names if bold else []) + _DEFAULT_FONT_NAMES:
        if n.lower() in idx:
            return idx[n.lower()]
    return next(iter(idx.values()), None)


def load_font(font: str | None, size: int, bold: bool = False):
    from PIL import ImageFont

    path = find_font(font, bold)
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def parse_color(c: Any, default=(255, 255, 255, 255)) -> tuple[int, int, int, int]:
    """'#RRGGBB', '#RRGGBBAA', 'red', [r,g,b], [r,g,b,a] -> RGBA tuple."""
    from PIL import ImageColor

    if c is None:
        return default
    if isinstance(c, (list, tuple)):
        vals = [int(x) for x in c]
        if len(vals) == 3:
            vals.append(255)
        if len(vals) != 4:
            raise MediaError(f"Colour lists need 3 or 4 numbers, got {c!r}")
        return tuple(max(0, min(255, v)) for v in vals)  # type: ignore[return-value]
    s = str(c).strip()
    if s.startswith("#") and len(s) == 9:
        return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5, 7))  # type: ignore[return-value]
    try:
        rgba = ImageColor.getcolor(s, "RGBA")
    except ValueError as e:
        raise MediaError(f"Unknown colour {c!r}. Use a name ('red'), hex ('#ff8800', '#ff880080') or [r,g,b,a].") from e
    return rgba  # type: ignore[return-value]


def ffmpeg_color(c: Any) -> str:
    r, g, b, a = parse_color(c)
    return f"0x{r:02x}{g:02x}{b:02x}@{a / 255:.3f}"


# words people (and AIs) often reach for, mapped to the operation that does it
OP_HINTS = {
    "brightness": "adjust", "contrast": "adjust", "saturation": "adjust", "exposure": "adjust", "gamma": "adjust",
    "temperature": "white_balance", "tint": "white_balance", "warmth": "white_balance",
    "grayscale": "filter (name: 'bw')", "greyscale": "filter (name: 'bw')", "black_and_white": "filter (name: 'bw')",
    "sepia": "filter", "look": "filter", "preset": "filter", "colour_grade": "lut, filter or color_ops (video)", "color_grade": "lut, filter or color_ops (video)",
    "match_color": "the color_match tool", "color_match": "the color_match tool (photos and videos)", "shot_match": "the color_match tool", "make_lut": "the lut_create tool",
    "scale": "resize", "zoom_in": "zoom (video) or crop", "aspect": "crop (aspect) or reframe (video)",
    "logo": "overlay or watermark", "picture_in_picture": "overlay", "pip": "overlay", "caption": "text",
    "title": "text", "subtitle": "text (or the video_subtitles tool)", "blur_faces": "redact", "censor": "redact",
    "remove_object": "heal", "inpaint": "heal", "retouch": "heal", "speed_up": "tempo (audio) / video_speed tool",
    "slow_motion": "video_speed tool", "loudness": "normalize", "noise_reduction": "denoise",
    "bass": "eq", "treble": "eq", "highpass": "eq", "lowpass": "eq", "gain": "volume", "fade_in": "fade",
    "fade_out": "fade", "karaoke": "remove_vocals", "robot": "character", "vertical": "reframe (video) or crop", "auto_reframe": "the video_auto_reframe tool",
    "track": "the video_auto_reframe tool", "highlights": "the video_highlights tool",
    "trailer": "the video_highlights tool", "remove_fillers": "the edit_by_transcript tool",
    "fillers": "the edit_by_transcript tool", "remove_um": "the edit_by_transcript tool",
    "fit_length": "the audio_fit_length tool", "remix": "the audio_fit_length tool", "best_moments": "the video_highlights tool", "follow_subject": "the video_auto_reframe tool",
}


def unknown_op_message(kind: str, name: Any, available: list[str], elsewhere: Optional[dict[str, list[str]]] = None) -> str:
    import difflib

    msg = f"Unknown {kind} op {name!r}."
    key = str(name).lower().replace("-", "_").replace(" ", "_")
    hint = OP_HINTS.get(key)
    close = difflib.get_close_matches(key, available, n=3, cutoff=0.6)
    if not hint and not close:
        near = difflib.get_close_matches(key, list(OP_HINTS), n=1, cutoff=0.8)
        hint = OP_HINTS[near[0]] if near else None
    if hint:
        msg += f" Use {hint}."
    elif close:
        msg += f" Did you mean {', '.join(repr(c) for c in close)}?"
    for other_kind, ops in (elsewhere or {}).items():
        if key in ops:
            msg += f" ({key!r} is a {other_kind} operation.)"
    return msg + f" Available: {', '.join(sorted(available))}"


# Names an agent tends to guess, mapped to what the operations call them.
SETTING_SYNONYMS = {
    "scale": ["width_percent", "width", "zoom", "factor"], "size": ["width", "font_size", "size_percent"],
    "alpha": ["opacity"], "transparency": ["opacity"], "intensity": ["amount", "strength"], "level": ["amount"],
    "strength": ["amount"], "amount": ["strength"], "radius": ["amount", "sigma"], "color": ["colour"],
    "position": ["anchor"], "pos": ["anchor"], "align": ["anchor"], "duration": ["seconds"], "length": ["duration"],
    "fontsize": ["size", "font_size"], "font_size": ["size"], "file": ["path"], "src": ["path"], "image": ["path"],
    "start_time": ["start"], "end_time": ["end"], "db": ["gain_db", "db_change"], "gain": ["db", "gain_db", "volume"], "gain_db": ["db"], "decibels": ["db"],
    "volume": ["db", "factor"], "multiplier": ["factor"], "speed": ["factor"], "rate": ["factor", "fps"],
    "brightness_percent": ["brightness"], "angle": ["degrees"], "degrees": ["angle"],
}


def _suggest_setting(wrong: str, fields: list[str]) -> str:
    import difflib

    picks = [f for f in SETTING_SYNONYMS.get(wrong.lower(), []) if f in fields]
    picks += [f for f in difflib.get_close_matches(wrong, fields, n=2, cutoff=0.6) if f not in picks]
    return (" (did you mean " + " or ".join(picks[:2]) + "?)") if picks else ""


def explain_params(kind: str, name: str, err: Any, fields: Optional[list[str]] = None) -> str:
    """Turn a pydantic ValidationError into one readable line per problem, for the agent to fix its call."""
    parts = []
    for e in err.errors(include_url=False):
        field = ".".join(str(x) for x in e.get("loc", ())) or "params"
        typ = e.get("type", "")
        msg = str(e.get("msg", "")).removeprefix("Value error, ")
        if typ == "extra_forbidden":
            msg = "is not a setting of this operation" + _suggest_setting(field, fields or [])
        elif typ == "missing":
            msg = "is required"
        parts.append(f"{field} {msg}" if not msg.startswith(field) else msg)
    label = f"{kind} op '{name}'" if kind else f"'{name}'"
    return f"Bad settings for {label}: " + "; ".join(parts) + f". See list_operations(op='{name}') for its settings."
