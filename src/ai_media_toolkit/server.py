"""The MCP server: exposes the toolkit to any MCP client (Claude Code, Claude Desktop, ...)."""

from __future__ import annotations

import functools
import glob
import inspect
import io
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from . import __version__
from . import audio_ops as A
from . import image_ops as I
from . import motion as M
from . import motion_extra as MX
from . import nodes as NODES
from . import timeline as T
from . import video_ops as V
from .core import (IMAGE_EXTS, RAW_EXTS, MediaError, Workspace, ffmpeg_has_filter, find_font, find_tools, kind_of, load_font,
                   probe, summary)

try:  # mcp >= 2
    from mcp.server.mcpserver import Context as MCPContext
    from mcp.server.mcpserver import Image as MCPImage
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import Context as MCPContext  # type: ignore[no-redef]
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]
    from mcp.server.fastmcp import Image as MCPImage  # type: ignore[no-redef]

HEARTBEAT_SECONDS = float(os.environ.get("AI_MEDIA_HEARTBEAT_SECONDS", "5"))

INSTRUCTIONS = """\
AI Media Toolkit: a no-UI photo, video, audio and motion-graphics editor built for AI agents.

How to work:
1. workspace_info / project_open to pick a project. media_import copies the user's files in (a file, a
   folder, a pattern like ~/Movies/*.mov, or a list; optional: absolute paths can be used directly).
   Relative paths resolve inside the project folder. iPhone media works as-is (portrait video, HDR, HEIC).
2. media_probe to read size/duration/fps; image_analyze for brightness/colour stats.
3. Edit with the *_edit pipeline tools (image_edit, video_edit, audio_edit) by passing a list of
   operations, e.g. [{"op":"crop","aspect":"4:5"},{"op":"adjust","exposure":0.3,"contrast":0.2}].
   list_operations shows every op and its parameters.
4. Look at your result with media_preview (returns an actual image: photo, video contact sheet,
   or audio waveform) and iterate.
5. Bigger edits: timeline_render (clips + transitions + titles + music in one JSON),
   motion_render (keyframed After Effects-style animation from a JSON scene; motion_template gives
   ready-made scenes; motion_preview renders one frame to check layout first).
6. Shortcuts before building by hand: video_analyze (where the action, loud moments and shot changes are),
   video_highlights (best moments cut together), video_jump_cut and edit_by_transcript (cut pauses, filler
   words or phrases), video_auto_reframe (follow the subject into 9:16 or 1:1), video_export_social (one call,
   every platform's size), color_match / lut_create (matching looks), audio_fit_length (music to an exact length).
   The prompts (talking_head_cleanup, social_pack, podcast_clip, beat_montage, product_photos) are full recipes.
Every tool writes a NEW file (inputs are never changed) and logs to the project's history. Errors say what
to change; follow them rather than guessing again.
"""


def build_server(workspace: Optional[Workspace] = None) -> Any:
    ws = workspace or Workspace()
    ws.clean_tmp()
    mcp = _Server("ai-media-toolkit", instructions=INSTRUCTIONS)
    _register = mcp.tool

    def tool_decorator():
        def deco(fn):
            def run(kwargs):
                with ws.call_scope():
                    try:
                        return fn(**kwargs)
                    except MediaError:
                        raise
                    except Exception as e:  # surface a readable message to the AI instead of a hidden crash
                        raise MediaError(f"{type(e).__name__}: {e}") from e

            @functools.wraps(fn)
            async def wrapper(mcp_context: Any = None, **kwargs):
                # The work runs on a worker thread; meanwhile a short progress note goes out every few
                # seconds (only to clients that asked for progress), so long renders aren't mistaken for a hang.
                import anyio
                import contextvars

                started = anyio.current_time()
                result: dict[str, Any] = {}

                async def heartbeat():
                    n = 0
                    while True:
                        await anyio.sleep(HEARTBEAT_SECONDS)
                        n += 1
                        secs = int(anyio.current_time() - started)
                        try:
                            await mcp_context.report_progress(n, None, f"{fn.__name__}: still working ({secs}s)")
                        except Exception:  # noqa: BLE001 - progress is best-effort
                            return

                ctx_copy = contextvars.copy_context()
                async with anyio.create_task_group() as tg:
                    if mcp_context is not None:
                        tg.start_soon(heartbeat)
                    try:
                        result["value"] = await anyio.to_thread.run_sync(ctx_copy.run, run, kwargs)
                    except Exception as e:  # noqa: BLE001 - re-raised below, outside the task group
                        result["error"] = e
                    finally:
                        tg.cancel_scope.cancel()
                if "error" in result:
                    raise result["error"]
                return result["value"]

            sig = inspect.signature(fn, eval_str=True)
            params = list(sig.parameters.values())
            params.append(inspect.Parameter("mcp_context", inspect.Parameter.KEYWORD_ONLY, default=None,
                                            annotation=MCPContext))
            wrapper.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
            wrapper.__annotations__ = {**{p.name: p.annotation for p in params}, "return": sig.return_annotation}
            del wrapper.__wrapped__  # type: ignore[attr-defined]  # let the signature above stand
            return _register()(wrapper)
        return deco

    mcp.tool = tool_decorator  # type: ignore[method-assign]

    def res(path: str) -> Path:
        return V.sdr_version(ws.resolve_input(path), ws.project_dir / "cache")

    def done(tool: str, params: dict[str, Any], inputs: list[Path], outputs: list[Path], **extra: Any) -> dict[str, Any]:
        ws.log(tool, params, inputs, outputs)
        result: dict[str, Any] = {"ok": True}
        if len(outputs) == 1:
            result["output"] = str(outputs[0])
            result["info"] = summary(outputs[0])
        elif outputs:
            result["outputs"] = [str(o) for o in outputs]
        result.update(extra)
        return result

    def out_dir(name: str) -> Path:
        """A folder inside outputs/, refusing names that climb out of the workspace."""
        folder = (ws.outputs_dir / name).resolve()
        if not ws._output_allowed(folder / "x"):
            raise MediaError(f"Refusing to write outside the workspace: {folder}. Give a folder name inside outputs.")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def img_out(src_stem: str, op: str, output: Optional[str], fmt: Optional[str], default_ext: str, inputs: list[Path]) -> Path:
        ext = "." + (fmt or "").lower().lstrip(".") if fmt else (Path(output).suffix if output and Path(output).suffix else default_ext)
        if ext == ".jpeg":
            ext = ".jpg"
        return ws.output_path(output, stem=src_stem, op=op, ext=ext, inputs=inputs)

    # ================================================================ workspace & discovery

    @mcp.tool()
    def workspace_info() -> dict[str, Any]:
        """Show the workspace root, current project and its folders, and all project names."""
        return ws.info()

    @mcp.tool()
    def project_open(name: str) -> dict[str, Any]:
        """Open (or create) a project folder. Outputs then go to <workspace>/projects/<name>/outputs."""
        return ws.open_project(name)

    @mcp.tool()
    def media_list(subdir: str = "") -> list[dict[str, Any]]:
        """List media files in the current project ('' = everything, or 'inputs' / 'outputs')."""
        return ws.list_media(subdir)

    @mcp.tool()
    def media_import(source: str, name: Optional[str] = None, sources: Optional[list[str]] = None) -> dict[str, Any]:
        """Copy files into the project's inputs/ folder (originals are untouched). source can be a file, a folder
        (its photos, videos, audio, subtitles and LUTs) or a pattern like '~/Movies/trip/*.mp4'; sources takes
        several. name renames a single file. Files already there get a numbered name instead of being replaced."""
        from .core import AUDIO_EXTS, VIDEO_EXTS

        media_exts = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS | {".srt", ".vtt", ".cube", ".json"}
        files: list[Path] = []
        for item in [source, *(sources or [])]:
            if not item:
                continue
            pat = os.path.expanduser(str(item))
            if any(c in pat for c in "*?["):
                hits = [Path(h) for h in sorted(glob.glob(pat)) if Path(h).is_file()]
            else:
                p = Path(pat).resolve()
                if p.is_dir():
                    hits = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in media_exts)
                elif p.is_file():
                    hits = [p]
                else:
                    raise MediaError(f"No file or folder at {item}")
            if not hits:
                raise MediaError(f"Nothing to import from {item}")
            files += hits
        if name and len(files) > 1:
            raise MediaError("name can only rename a single file; leave it out when importing several.")
        if len(files) > 500:
            raise MediaError(f"That's {len(files)} files; import at most 500 at a time.")
        outs = []
        inputs_dir = ws.project_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            dest = inputs_dir / (name or src.name)
            k = 1
            while dest.exists():
                dest = inputs_dir / f"{Path(name or src.name).stem}-{k}{src.suffix}"
                k += 1
            shutil.copy2(src, dest)
            outs.append(dest)
        result = done("media_import", {"source": source, "sources": sources}, files, outs)
        result["imported"] = [f"inputs/{o.name}" for o in outs]
        return result

    @mcp.tool()
    def media_probe(path: str) -> dict[str, Any]:
        """Read a media file's properties: kind, width, height, duration, fps, codecs, audio channels, size.
        hdr: 'HLG' or 'PQ' marks HDR video; tools edit a normal-range copy of it so colours look right."""
        return probe(ws.resolve_input(path))

    @mcp.tool()
    def media_preview(path: str, frames: int = 6, max_size: int = 900, time: Optional[float] = None) -> Any:
        """SEE a file. Image -> downscaled copy. Video -> contact sheet of `frames` evenly spaced frames with
        timestamps (or one frame at `time`). Audio -> waveform. Use this after every edit to check the result."""
        src = res(path)
        k = probe(src)["kind"]
        if k == "image":
            im = I.load_image(src).convert("RGBA")
            im.thumbnail((max_size, max_size))
            bg = Image.new("RGB", im.size, (40, 40, 40))
            # checkerboard for transparency
            d = ImageDraw.Draw(bg)
            for y in range(0, im.height, 16):
                for x in range(0, im.width, 16):
                    if (x // 16 + y // 16) % 2:
                        d.rectangle((x, y, x + 15, y + 15), fill=(70, 70, 70))
            bg.paste(im, mask=im.getchannel("A"))
            sheet = bg
        elif k == "video":
            tmpdir = ws.tmp_dir / f"preview-{os.getpid()}-{id(src)}"
            shutil.rmtree(tmpdir, ignore_errors=True)
            if time is not None:
                paths = V.extract_frames(src, tmpdir, times=[time], fmt="jpg", width=max_size)
            else:
                paths = V.extract_frames(src, tmpdir, count=max(1, min(16, frames)), fmt="jpg", width=480)
            ims = [Image.open(p).convert("RGB") for p in paths]
            labels = [p.stem.split("_")[-1] for p in paths]
            sheet = _grid(ims, labels, columns=min(3, len(ims)), max_width=max_size * 2 if len(ims) > 1 else max_size)
            shutil.rmtree(tmpdir, ignore_errors=True)
        elif k == "audio":
            wf = ws.tmp_file(".png")
            A.waveform(src, wf, width=max_size, height=max(120, max_size // 4))
            sheet = Image.open(wf).convert("RGB")
            wf.unlink(missing_ok=True)
        else:
            raise MediaError(f"Cannot preview {src.name}")
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=82)
        return MCPImage(data=buf.getvalue(), format="jpeg")

    @mcp.tool()
    def history(limit: int = 30) -> list[dict[str, Any]]:
        """The project's edit log: every tool call with its parameters, inputs and outputs (newest last)."""
        return ws.history(limit)

    @mcp.tool()
    def list_operations(category: str = "all", op: Optional[str] = None) -> dict[str, Any]:
        """Every operation usable in image_edit, video_edit and audio_edit, with parameter schemas; plus motion
        templates, presets, easings and video transitions. category: image | video | audio | motion | all.
        Pass op to see a single operation in full."""
        out: dict[str, Any] = {}

        def describe(models: dict[str, Any]) -> list[dict[str, Any]]:
            items = []
            for name, m in models.items():
                if op and name != op:
                    continue
                schema = m.model_json_schema()
                props = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "default", "enum", "description", "anyOf")}
                         for k, v in schema.get("properties", {}).items()}
                items.append({"op": name, "description": " ".join((m.__doc__ or "").split()), "params": props,
                              "required": schema.get("required", [])})
            return items

        if category in ("image", "all"):
            out["image_ops"] = describe({k: v.model for k, v in I.IMAGE_OPS.items()})
        if category in ("video", "all"):
            out["video_ops"] = describe(V.VIDEO_OPS)
            if not op:
                out["video_transitions"] = ["none"] + V.XFADE_TRANSITIONS
                out["timeline_example"] = V.timeline_json_schema_hint()
        if category in ("audio", "all"):
            out["audio_ops"] = describe(A.AUDIO_OPS)
        if category in ("motion", "all") and not op:
            out["motion"] = {"templates": M.TEMPLATES, "styles": list(M.STYLES), "in_out_presets": M.IN_PRESETS,
                             "easings": list(M.EASINGS), "animatable": sorted(M.ANIMATABLE),
                             "layer_types": ["text", "rect", "ellipse", "line", "image", "video", *M.EXTRA_LAYERS],
                             "scene_format": (M.__doc__ or "").strip(),
                             "extra_layers_and_effects": (MX.__doc__ or "").strip()}
        return out

    @mcp.tool()
    def doctor() -> dict[str, Any]:
        """Check the installation: ffmpeg/ffprobe, key filters, optional AI background removal, fonts, workspace."""
        t = find_tools()
        from . import ai_models as AI
        from . import hwaccel as HW

        try:
            import onnxruntime  # type: ignore  # noqa: F401
            has_ort = True
        except ImportError:
            has_ort = False
        models = AI.status()
        return {
            "version": __version__, "python": sys.version.split()[0], "ffmpeg": t.ffmpeg, "ffprobe": t.ffprobe,
            "filters": {f: ffmpeg_has_filter(f) for f in ("xfade", "lut3d", "chromakey", "loudnorm", "deshake", "minterpolate", "afftdn")},
            "gpu_video": HW.status(),
            "ai_models": {"onnxruntime": has_ort, "downloaded": [m["name"] for m in models["models"] if m["downloaded"]],
                          "downloads_allowed": models["downloads_allowed"],
                          "accelerators": AI.providers() if has_ort else []},
            "default_font": find_font(None), "workspace": ws.info(),
        }

    @mcp.tool()
    def ai_models(action: str = "status", model: str = "standard") -> dict[str, Any]:
        """The trained AI models behind subject masks and background removal.
        action: status (what's downloaded, sizes, licences, cache folder) | download (fetch model now, so the
        first edit doesn't wait; checked against its SHA-256) | remove (delete a downloaded model).
        model: fast (U^2-Net small, 4.6 MB) | standard (IS-Net, 179 MB, default) | best (BiRefNet, 224 MB,
        sharpest hair, slow and needs ~7 GB memory on CPU)."""
        from . import ai_models as AI

        if action == "status":
            return AI.status()
        s = AI.spec(model)
        if action == "download":
            path = AI.download(s)
            return {"model": s.name, "file": str(path), "size_mb": round(s.size / 1e6, 1), "licence": s.licence,
                    "source": s.about, "checksum": "verified"}
        if action == "remove":
            p = AI.cached_path(s)
            existed = p.exists()
            if existed:
                p.unlink()
            return {"model": s.name, "removed": existed}
        raise MediaError("action is status, download or remove.")

    # ================================================================ images

    @mcp.tool()
    def image_edit(input: str, operations: list[dict[str, Any]], output: Optional[str] = None,
                   format: Optional[str] = None, quality: int = 92) -> dict[str, Any]:
        """Edit a photo with a pipeline of operations applied in order, saved as a new file.
        Each operation: {"op": name, ...params}. Ops: crop, resize, rotate, flip, pad, round_corners, adjust
        (exposure/contrast/saturation/temperature/...), levels, curves, auto_enhance, color_balance, filter
        (looks), lut (.cube), blur, sharpen, denoise, vignette, grain, pixelate, stylize, chroma_key, opacity,
        text, shape, gradient, overlay (another image), remove_background, trim, selective (edit inside a mask:
        rect/ellipse/linear/radial/luminance/color/alpha/image), mask_to_alpha, hsl (per-colour mixer), split_tone,
        gradient_map, channel_mixer, replace_color, color_match (to a reference photo), white_balance, dehaze,
        perspective (straighten/keystone), lens (distortion, chromatic aberration), mirror, smart_crop, fit_blur,
        redact, heal (remove spots/objects), glitch, drop_shadow, outline, watermark, border, threshold, bloom,
        halftone. See list_operations('image').
        format: png | jpg | webp | tif (default keeps the input's format; png if transparency is added)."""
        src = res(input)
        im = I.load_image(src)
        for op in operations:
            im = I.apply_op(im, op, res)
        default_ext = src.suffix.lower() if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff") else ".png"
        if src.suffix.lower() in (".heic", ".heif") or src.suffix.lower() in RAW_EXTS:
            default_ext = ".jpg"
        if im.mode == "RGBA" and default_ext in (".jpg", ".jpeg") and im.getchannel("A").getextrema()[0] < 255:
            default_ext = ".png"
        out = img_out(src.name, "edit", output, format, default_ext, [src])
        I.save_image(im, out, quality)
        return done("image_edit", {"operations": operations, "format": format}, [src], [out])

    @mcp.tool()
    def image_batch(inputs: list[str], operations: list[dict[str, Any]], output_folder: Optional[str] = None,
                    format: Optional[str] = None, quality: int = 92) -> dict[str, Any]:
        """Apply the same image_edit pipeline to many photos. inputs may contain glob patterns
        ('inputs/*.jpg'). Outputs go to outputs/<output_folder or 'batch'>/."""
        files: list[Path] = []
        for pat in inputs:
            if any(ch in pat for ch in "*?["):
                base = pat if os.path.isabs(os.path.expanduser(pat)) else str(ws.project_dir / pat)
                files += [Path(p).resolve() for p in sorted(glob.glob(os.path.expanduser(base)))
                          if Path(p).suffix.lower() in IMAGE_EXTS]
            else:
                files.append(res(pat))
        if not files:
            raise MediaError("No images matched.")
        folder = out_dir(output_folder or "batch")
        outs, errors = [], []
        for f in files:
            try:
                im = I.load_image(f)
                for op in operations:
                    im = I.apply_op(im, op, res)
                ext = "." + format.lstrip(".").replace("jpeg", "jpg") if format else (f.suffix.lower() or ".png")
                if ext in (".heic", ".heif") or ext in RAW_EXTS:
                    ext = ".jpg"  # phone and camera RAW photos can't be written back in their own format
                o = ws.output_path(str(folder / (f.stem + ext)), stem=f.name, op="batch", ext=ext, inputs=[f])
                I.save_image(im, o, quality)
                outs.append(o)
            except MediaError as e:
                errors.append({"file": str(f), "error": str(e)})
        return done("image_batch", {"operations": operations}, files, outs, count=len(outs), errors=errors)

    @mcp.tool()
    def image_create(width: int = 1080, height: int = 1080, background: Any = "white",
                     gradient: Optional[list[Any]] = None, gradient_direction: str = "vertical",
                     operations: Optional[list[dict[str, Any]]] = None, output: Optional[str] = None) -> dict[str, Any]:
        """Make a new image from scratch (poster, thumbnail, social post, card): a solid or gradient canvas,
        then any image_edit operations on top (text, shape, overlay of other images, ...)."""
        if gradient:
            im = I.gradient_image(width, height, gradient, gradient_direction)
        else:
            from .core import parse_color

            im = Image.new("RGBA", (width, height), parse_color(background))
        for op in operations or []:
            im = I.apply_op(im, op, res)
        out = img_out("canvas", "create", output, None, ".png", [])
        I.save_image(im, out)
        return done("image_create", {"width": width, "height": height, "operations": operations}, [], [out])

    @mcp.tool()
    def image_composite(layers: list[dict[str, Any]], width: Optional[int] = None, height: Optional[int] = None,
                        background: Any = [0, 0, 0, 0], output: Optional[str] = None) -> dict[str, Any]:
        """Stack several images like Photoshop layers (bottom first). Each layer: {path, x, y | anchor, margin,
        width | width_percent, opacity, blend_mode (normal, multiply, screen, overlay, soft_light, add, ...),
        rotation, operations: [image ops applied to that layer first]}. Canvas size defaults to the first layer."""
        from .core import parse_color

        if not layers:
            raise MediaError("layers is empty")
        srcs = [res(L["path"]) for L in layers]
        first = I.load_image(srcs[0])
        W, H = width or first.width, height or first.height
        canvas = Image.new("RGBA", (W, H), parse_color(background))
        for L, src in zip(layers, srcs):
            im = I.to_rgba(I.load_image(src))
            for op in L.get("operations", []):
                im = I.apply_op(im, op, res)
            tw = L.get("width") or (int(W * L["width_percent"] / 100) if L.get("width_percent") else None)
            if tw:
                im = im.resize((int(tw), max(1, round(im.height * tw / im.width))), Image.LANCZOS)
            if L.get("rotation"):
                im = im.rotate(L["rotation"], resample=Image.BICUBIC, expand=True)
            if L.get("x") is not None and L.get("y") is not None:
                x, y = int(L["x"]), int(L["y"])
            else:
                x, y = I.anchor_xy(L.get("anchor", "center"), im.width, im.height, W, H, int(L.get("margin", 0)))
            canvas = I.composite_layer(canvas, im, x, y, L.get("blend_mode", "normal"), float(L.get("opacity", 1.0)))
        out = img_out(srcs[0].name, "composite", output, None, ".png", srcs)
        I.save_image(canvas, out)
        return done("image_composite", {"layers": layers}, srcs, [out])

    @mcp.tool()
    def image_grid(inputs: list[str], columns: int = 3, cell_width: int = 600, cell_height: Optional[int] = None,
                   gap: int = 12, background: Any = "white", labels: bool = False, fit: str = "fill",
                   output: Optional[str] = None) -> dict[str, Any]:
        """Collage / contact sheet: arrange images in a grid. fit: fill (crop to cells) or fit (letterbox).
        labels writes each file name under its cell."""
        from .core import parse_color

        srcs = [res(p) for p in inputs]
        ims = [I.load_image(s).convert("RGBA") for s in srcs]
        ch = cell_height or cell_width
        cells = []
        for im in ims:
            if fit == "fill":
                cells.append(I.ImageOps.fit(im, (cell_width, ch), Image.LANCZOS))
            else:
                c = Image.new("RGBA", (cell_width, ch), (0, 0, 0, 0))
                im.thumbnail((cell_width, ch))
                c.paste(im, ((cell_width - im.width) // 2, (ch - im.height) // 2), im)
                cells.append(c)
        rows = (len(cells) + columns - 1) // columns
        lab_h = 40 if labels else 0
        W = columns * cell_width + (columns + 1) * gap
        H = rows * (ch + lab_h) + (rows + 1) * gap
        sheet = Image.new("RGBA", (W, H), parse_color(background))
        font = load_font(None, 22)
        d = ImageDraw.Draw(sheet)
        for k, c in enumerate(cells):
            r, col = divmod(k, columns)
            x, y = gap + col * (cell_width + gap), gap + r * (ch + lab_h + gap)
            sheet.alpha_composite(c, (x, y))
            if labels:
                d.text((x + 4, y + ch + 8), srcs[k].name[:48], fill=(60, 60, 60), font=font)
        out = img_out("grid", "grid", output, None, ".png", srcs)
        I.save_image(sheet, out)
        return done("image_grid", {"columns": columns}, srcs, [out])

    @mcp.tool()
    def image_remove_background(input: str, method: str = "auto", model: Optional[str] = None,
                                output: Optional[str] = None) -> dict[str, Any]:
        """Cut out the subject onto transparency (PNG). method: auto (trained AI model, downloaded once; else
        corner_flood) | ai (model: fast, standard or best) | rembg (if installed) | corner_flood (plain/studio
        backgrounds). For green screens use image_edit with chroma_key."""
        src = res(input)
        op = {"op": "remove_background", "method": method}
        if model:
            op["model"] = model
        im = I.apply_op(I.load_image(src), op, res)
        out = img_out(src.name, "cutout", output, "png", ".png", [src])
        I.save_image(im, out)
        return done("image_remove_background", {"method": method}, [src], [out])

    @mcp.tool()
    def image_convert(input: str, format: str = "webp", quality: int = 88, max_size: Optional[int] = None,
                      output: Optional[str] = None) -> dict[str, Any]:
        """Convert/compress an image: png, jpg, webp, tif, bmp, gif. max_size limits the longest side (px)."""
        src = res(input)
        im = I.load_image(src)
        if max_size:
            im.thumbnail((max_size, max_size), Image.LANCZOS)
        out = img_out(src.name, "convert", output, format, ".webp", [src])
        I.save_image(im, out, quality)
        return done("image_convert", {"format": format, "quality": quality, "max_size": max_size}, [src], [out],
                    original_bytes=src.stat().st_size)

    @mcp.tool()
    def image_analyze(input: str) -> dict[str, Any]:
        """Measure a photo to decide edits: mean brightness, contrast, saturation, clipped shadows/highlights %,
        colour cast, dominant colours, sharpness estimate, and simple suggestions."""
        import numpy as np

        src = res(input)
        im = I.load_image(src).convert("RGB")
        small = im.copy()
        small.thumbnail((512, 512))
        a = np.asarray(small, np.float32) / 255
        L = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        sat = (a.max(-1) - a.min(-1))
        means = a.reshape(-1, 3).mean(0)
        q = small.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
        pal = q.getpalette()[:15]
        counts = sorted(q.getcolors(), reverse=True)
        dominant = [{"hex": "#%02x%02x%02x" % tuple(pal[i * 3:i * 3 + 3]), "share": round(c / L.size, 3)} for c, i in counts]
        gy, gx = np.gradient(L)
        sharp = float(np.var(gx) + np.var(gy)) * 1000
        stats = {
            "width": im.width, "height": im.height, "mean_brightness": round(float(L.mean()), 3),
            "contrast_std": round(float(L.std()), 3), "mean_saturation": round(float(sat.mean()), 3),
            "clipped_shadows_pct": round(float((L < 0.02).mean() * 100), 2),
            "clipped_highlights_pct": round(float((L > 0.98).mean() * 100), 2),
            "color_cast_rgb": [round(float(m - means.mean()), 3) for m in means],
            "dominant_colors": dominant, "sharpness": round(sharp, 2),
        }
        tips = []
        if stats["mean_brightness"] < 0.35:
            tips.append("Underexposed: try adjust exposure +0.5 or shadows +0.4")
        if stats["mean_brightness"] > 0.7:
            tips.append("Bright: try adjust exposure -0.3 or highlights -0.4")
        if stats["contrast_std"] < 0.15:
            tips.append("Flat: try adjust contrast +0.25 or auto_enhance")
        if stats["mean_saturation"] < 0.12:
            tips.append("Muted colours: try adjust vibrance +0.3")
        cast = stats["color_cast_rgb"]
        if max(map(abs, cast)) > 0.05:
            tips.append("Colour cast: try auto_enhance (auto white balance) or adjust temperature/tint")
        if sharp < 1.0:
            tips.append("Soft: try sharpen amount 1.0")
        stats["suggestions"] = tips
        return stats

    @mcp.tool()
    def image_compare(a: str, b: str, output: Optional[str] = None) -> dict[str, Any]:
        """Compare two images (e.g. before/after): difference metrics plus a side-by-side image."""
        import numpy as np

        pa, pb = res(a), res(b)
        ia, ib = I.load_image(pa).convert("RGB"), I.load_image(pb).convert("RGB")
        ibr = ib.resize(ia.size)
        x, y = np.asarray(ia, np.float32), np.asarray(ibr, np.float32)
        mse = float(((x - y) ** 2).mean())
        psnr = 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
        h = 600
        sa = ia.resize((max(1, int(ia.width * h / ia.height)), h))
        sb = ib.resize((max(1, int(ib.width * h / ib.height)), h))
        side = Image.new("RGB", (sa.width + sb.width + 10, h), "white")
        side.paste(sa, (0, 0))
        side.paste(sb, (sa.width + 10, 0))
        out = img_out(pa.name, "compare", output, "jpg", ".jpg", [pa, pb])
        I.save_image(side, out)
        return done("image_compare", {}, [pa, pb], [out], mean_abs_diff=round(float(np.abs(x - y).mean()), 3),
                    psnr_db=round(psnr, 2), same_size=ia.size == ib.size)

    @mcp.tool()
    def image_palette(input: str, count: int = 6, swatch: bool = True) -> dict[str, Any]:
        """Extract the main colours of an image (hex, rgb, share of the picture), e.g. to build a matching
        title card or brand palette. swatch=true also saves a colour-strip PNG."""
        from . import image_extra as X

        src = res(input)
        cols = X.palette(I.load_image(src), max(1, min(16, count)))
        if not swatch:
            return {"ok": True, "colors": cols}
        out = img_out(src.name, "palette", None, "png", ".png", [src])
        I.save_image(X.palette_swatch(cols), out)
        return done("image_palette", {"count": count}, [src], [out], colors=cols)

    @mcp.tool()
    def image_export_sizes(input: str, sizes: list[str], method: str = "smart_crop", format: str = "jpg",
                           quality: int = 90) -> dict[str, Any]:
        """Make social-media / web versions of one image in a single call. sizes: preset names
        (instagram_square, instagram_portrait, instagram_story, tiktok, youtube_thumbnail, youtube_banner,
        x_post, facebook_post, facebook_cover, linkedin_post, linkedin_banner, pinterest_pin, og_image,
        desktop_wallpaper, phone_wallpaper) or 'WIDTHxHEIGHT'. method: smart_crop (keep the interesting
        part), center_crop, or fit_blur (whole image on a blurred fill)."""
        from . import image_extra as X

        if method not in ("smart_crop", "center_crop", "fit_blur"):
            raise MediaError("method must be smart_crop, center_crop or fit_blur")
        src = res(input)
        im = I.load_image(src)
        outs = []
        for name in sizes:
            if name in X.SOCIAL_SIZES:
                w, h = X.SOCIAL_SIZES[name]
            else:
                try:
                    w, h = (int(v) for v in name.lower().split("x"))
                except ValueError:
                    raise MediaError(f"Unknown size {name!r}. Presets: {', '.join(X.SOCIAL_SIZES)} or 'WIDTHxHEIGHT'") from None
            if method == "smart_crop":
                o = X.smart_crop(im, X.SmartCrop(width=w, height=h))
            elif method == "fit_blur":
                o = X.fit_blur(im, X.FitBlur(width=w, height=h))
            else:
                o = I.ImageOps.fit(I.to_rgba(im), (w, h), Image.LANCZOS)
            out = ws.output_path(None, stem=src.name, op=name if name in X.SOCIAL_SIZES else name.replace("x", "_"), ext="." + format.lower().lstrip("."), inputs=[src])
            I.save_image(o, out, quality)
            outs.append(out)
        return done("image_export_sizes", {"sizes": sizes, "method": method}, [src], outs)

    @mcp.tool()
    def image_mask_preview(input: str, mask: Any, max_size: int = 900) -> Any:
        """SEE a selection before using it in a 'selective' op: returns the image with the masked area
        tinted red (one mask object or a list, same format as selective's mask)."""
        from pydantic import TypeAdapter, ValidationError

        from . import image_extra as X

        src = res(input)
        im = I.to_rgba(I.load_image(src))
        try:
            m = TypeAdapter(X.Union[X.Mask, list[X.Mask]]).validate_python(mask)
        except ValidationError as e:
            raise MediaError(f"Bad mask: {e.errors(include_url=False)}") from None
        arr = X.combine_masks(im, m, res)
        red = Image.new("RGBA", im.size, (255, 40, 40, 255))
        shown = X.blend_with_mask(im, red, arr, 0.55).convert("RGB")
        shown.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        shown.save(buf, "JPEG", quality=85)
        return MCPImage(data=buf.getvalue(), format="jpeg")

    # ================================================================ video

    @mcp.tool()
    def video_edit(input: str, operations: list[dict[str, Any]], start: Optional[float] = None,
                   end: Optional[float] = None, output: Optional[str] = None, quality: int = 18,
                   preset: str = "medium") -> dict[str, Any]:
        """Edit a video with a pipeline of operations, rendered in one pass. Optional start/end trims first.
        Ops: crop (incl. aspect '9:16'), resize, rotate, flip, adjust, color_balance, filter (looks), curves,
        lut, color_ops (any photo colour ops, baked into a LUT), blur, sharpen, denoise, vignette, grain, pixelate,
        stabilize (two-pass vidstab when available), fade,
        fps, text (styled titles with start/end/fade), overlay (logo/image/video picture-in-picture, optional
        chroma_key), volume, mute, normalize_audio, reframe (16:9 -> 9:16 with blurred fill / smart crop / pad),
        zoom (animated punch-in), shake, mirror, letterbox, hsl, split_tone, white_balance, posterize, glow,
        chromatic_aberration, glitch, vhs, motion_blur, trails, edges, redact (blur boxes), timecode,
        progress_bar. See list_operations('video'). quality = CRF (lower is better, 18 is near-lossless).
        Output .mp4 (default), .mov, .mkv or .webm."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op="edit", ext=".mp4", inputs=[src])
        V.edit_video(src, out, operations, res, ws.tmp_file, start=start, end=end, crf=quality, preset=preset)
        return done("video_edit", {"operations": operations, "start": start, "end": end}, [src], [out])

    @mcp.tool()
    def video_grade(input: str, nodes: list[dict[str, Any]], start: Optional[float] = None,
                    end: Optional[float] = None, preview_at: Optional[float] = None,
                    output: Optional[str] = None, quality: int = 18, preset: str = "medium") -> Any:
        """Colour-grade a video like DaVinci Resolve's colour page: a stack of NODES applied in order to every
        frame. Each node: {"name", "operations": [any photo ops: adjust, curves (per channel), levels, hsl,
        split_tone, white_balance, channel_mixer, color_balance, lut_file, filter, blur, sharpen, denoise,
        glow, vignette, text, redact, ...], "window": mask or list of masks (rect/ellipse/linear/radial/image,
        px or '%', feather, invert) = power window, "qualifier": colour/luminance mask worked out per frame
        (e.g. {"kind":"color","color":"#d9a07a","tolerance":0.15} for skin, {"kind":"luminance","low":0.7} for
        highlights), "track": true = the window follows what is under it, "mix": 0-1 strength, "enabled"}.
        ANY number can be keyframed: {"keyframes":[{"t":0,"v":0},{"t":2,"v":0.6,"ease":"ease_in_out"}]}
        or driven by an expression like After Effects': {"expression": "0.3 + 0.1*sin(time*4)"}, optionally with
        keyframes or a plain "value" to work from (see motion_render for the functions)
        (t = seconds from the start of the output). preview_at = seconds: grade just that frame and return it
        as an image to check before the full render. Size-changing ops (crop, resize, rotate) belong in video_edit.
        Slower than video_edit (frame by frame), so use video_edit for simple whole-frame looks."""
        from . import frame_engine as FE

        src = res(input)
        s = float(start or 0.0)
        if preview_at is not None:
            out = ws.output_path(None, stem=src.name, op=f"grade_preview_{preview_at:g}s", ext=".jpg", inputs=[src])
            FE.preview(src, out, nodes, res, float(preview_at), start=s)
            done("video_grade", {"nodes": nodes, "preview_at": preview_at}, [src], [out])
            im = Image.open(out).convert("RGB")
            im.thumbnail((1200, 1200))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            return MCPImage(data=buf.getvalue(), format="jpeg")
        out = ws.output_path(output, stem=src.name, op="grade", ext=".mp4", inputs=[src])
        info = FE.render(src, out, nodes, res, start=s, end=end, crf=quality, preset=preset)
        return done("video_grade", {"nodes": nodes, "start": start, "end": end}, [src], [out], **info)

    @mcp.tool()
    def video_hdr_grade(input: str, nodes: list[dict[str, Any]], output_format: str = "hdr10",
                        max_nits: float = 1000, start: Optional[float] = None, end: Optional[float] = None,
                        preview_at: Optional[float] = None, output: Optional[str] = None,
                        quality: int = 18) -> Any:
        """Grade HDR footage in full HDR, like DaVinci Resolve's HDR palette (video_grade is 8-bit SDR and would
        clip it). Frames are graded as 32-bit linear light in Rec.2020 with 1.0 = diffuse white (203 nits), so
        highlights keep their headroom. Works on HDR10/PQ, HLG (iPhone) and normal SDR clips.
        nodes: like video_grade, each {"operations": [...], "window"/"qualifier": masks, "mix", "enabled"}, with
        operations: exposure {stops}; white_balance {temperature, tint} (-1..1); contrast {amount, pivot};
        saturation {amount}; cdl {slope, offset, power: [r,g,b], saturation} (ASC CDL); lift_gamma_gain
        {lift, gamma, gain: [r,g,b]}; shadows {amount}; highlights {amount} (-1..1); tint_color {color, amount}.
        Any number can be keyframed. output_format: hdr10 (PQ) | hlg | sdr (Rec.709 with highlights rolled
        off smoothly, a proper HDR-to-SDR version). max_nits: brightest HDR highlight (400-10000, default 1000; for sdr, the source's brightest light);
        brighter light rolls off into it. preview_at = seconds: grade one frame and return an SDR picture plus
        its brightest and average nits."""
        from . import hdr_grade as HG

        src = ws.resolve_input(input)  # the original: the working copy is already SDR
        s = float(start or 0.0)
        if preview_at is not None:
            out = ws.output_path(None, stem=src.name, op=f"hdr_preview_{preview_at:g}s", ext=".jpg", inputs=[src])
            stats = HG.preview(src, out, nodes, res, float(preview_at), start=s)
            done("video_hdr_grade", {"nodes": nodes, "preview_at": preview_at}, [src], [out])
            im = Image.open(out).convert("RGB")
            im.thumbnail((1200, 1200))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            return [MCPImage(data=buf.getvalue(), format="jpeg"), stats]
        fmt = output_format.lower().replace("-", "").replace("_", "")
        fmt = {"pq": "hdr10", "hdr": "hdr10", "hdr10": "hdr10", "hlg": "hlg", "sdr": "sdr", "rec709": "sdr"}.get(fmt, fmt)
        out = ws.output_path(output, stem=src.name, op=f"hdrgrade_{fmt}", ext=".mp4", inputs=[src])
        info = HG.render(src, out, nodes, res, output=fmt, max_nits=float(max_nits), start=s, end=end, crf=quality)
        return done("video_hdr_grade", {"nodes": nodes, "output_format": fmt, "max_nits": max_nits}, [src], [out],
                    **info)

    @mcp.tool()
    def video_camera_track(input: str, start: float = 0, end: Optional[float] = None,
                           focal_mm: Optional[float] = None, sensor_mm: float = 36, fov: Optional[float] = None,
                           camera_height: float = 1.6, max_points: int = 500, max_frames: int = 150,
                           output: Optional[str] = None) -> dict[str, Any]:
        """3D camera tracking (match moving), like After Effects' 3D Camera Tracker, Blender's or Resolve's
        camera tracker: works out how the real camera moved through the scene so 3D objects, text or effects
        can be added that stick to it. Follows hundreds of points, solves the camera path, lens and a 3D point
        cloud, and finds the ground. Writes a .json (camera position and rotation per frame, lens, points) and a
        Blender script (.py: Scripting > Open > Run Script) that builds the animated camera with the footage
        behind it. Best on shots that move through a detailed scene; a tripod pan is detected and solved as
        rotation only. Lens: give focal_mm (+ sensor_mm, 36 = full frame) or fov (horizontal degrees) if known;
        otherwise it is estimated, staying with a typical 60 degree lens unless the footage clearly says
        otherwise. camera_height (metres) sets the scale. Long clips are tracked on every Nth frame so at most
        max_frames are used. solve_error_px under about 1 means a good solve."""
        from . import camera_solve as CS

        src = ws.resolve_input(input)
        res = CS.solve(src, start=float(start or 0), end=end, focal_mm=focal_mm, sensor_mm=sensor_mm, fov=fov,
                       camera_height=camera_height, max_points=max_points, max_frames=max_frames)
        js = ws.output_path(output, stem=src.name, op="camera_solve", ext=".json", inputs=[src])
        py = js.with_suffix(".py")
        CS.write_outputs(res, js, py, src)
        good = res["solve_error_px"] < 1.0
        summary_ = {k: res[k] for k in ("kind", "lens", "focal_mm", "fov_deg", "solve_error_px",
                                         "median_error_px", "points_3d", "ground", "every")}
        return done("video_camera_track", {"start": start, "end": end, "focal_mm": focal_mm, "fov": fov},
                    [src], [js, py], frames_solved=len(res["frames"]), quality="good" if good else
                    "rough: try giving the lens (focal_mm or fov), a shorter section, or a shot with more detail",
                    **summary_)

    @mcp.tool()
    def video_track(input: str, x: Any, y: Any, width: Any, height: Any, start: float = 0,
                    end: Optional[float] = None, every: float = 0.1) -> dict[str, Any]:
        """Follow an object through a video, like After Effects' tracker: draw a box around it on the frame at
        `start` (px or '%' of the frame). Returns keyframes every `every` seconds with the centre (cx, cy) and
        top-left (x, y) of the box in pixels, a confidence per keyframe (below 0.5 = shaky), how far it moved,
        and times where the track got shaky. Use the keyframes to pin text, a blur or an overlay to the object
        (video_edit text/overlay/redact positions), or use video_grade's track:true for windows."""
        from . import image_extra as IX
        from . import tracking as TR

        src = res(input)
        info = probe(src)
        if not info.get("has_video"):
            raise MediaError(f"{src.name} has no picture to track.")
        W, H = int(info["width"]), int(info["height"])
        box = (IX._len(x, W), IX._len(y, H), IX._len(width, W), IX._len(height, H))
        tr = TR.track_box(src, box, start=float(start or 0), end=end)
        summ = TR.track_summary(tr, every=max(0.02, float(every)))
        ws.log("video_track", {"box": list(box), "start": start, "end": end}, [src], [])
        return {"ok": True, "box_size": [round(box[2], 1), round(box[3], 1)], **summ}

    @mcp.tool()
    def media_scopes(input: str, time: Optional[float] = None) -> Any:
        """READ an image or a video frame like a colourist: returns a scope sheet (picture, luma waveform,
        RGB parade, vectorscope with the skin-tone line, histogram) plus numbers: black/white points, midtones,
        clipped highlights and crushed shadows (%), channel averages, saturation, colour cast and its strength,
        contrast, skin-tone hue vs the skin-tone line, and plain hints on what to fix. time = seconds for
        a video (default: the middle)."""
        import json

        from . import scopes as SC

        src = res(input)
        info = probe(src)
        if info["kind"] == "image":
            im = I.load_image(src).convert("RGB")
            label = ""
        elif info["kind"] == "video":
            t = float(time) if time is not None else float(info.get("duration") or 0) / 2
            tmpdir = ws.tmp_dir / f"scopes-{os.getpid()}-{id(src)}"
            shutil.rmtree(tmpdir, ignore_errors=True)
            paths = V.extract_frames(src, tmpdir, times=[t], fmt="png")
            if not paths:
                raise MediaError(f"No frame at {t}s in {src.name}.")
            im = Image.open(paths[0]).convert("RGB")
            shutil.rmtree(tmpdir, ignore_errors=True)
            label = f"{t:.2f}s"
        else:
            raise MediaError(f"{src.name} is audio. Use audio_analyze or audio_spectrogram instead.")
        numbers = SC.scope_numbers(im)
        sheet = SC.scope_sheet(im, label)
        out = ws.output_path(None, stem=src.name, op="scopes", ext=".png", inputs=[src])
        sheet.save(out)
        done("media_scopes", {"time": time}, [src], [out])
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        numbers["scope_sheet"] = str(out)
        return [MCPImage(data=buf.getvalue(), format="jpeg"), json.dumps(numbers, indent=1)]

    @mcp.tool()
    def video_trim(input: str, start: float = 0, end: Optional[float] = None, duration: Optional[float] = None,
                   fast_copy: bool = False, output: Optional[str] = None) -> dict[str, Any]:
        """Cut out a section (seconds). fast_copy=true is instant and lossless but snaps to keyframes."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op="trim", ext=src.suffix or ".mp4", inputs=[src])
        V.trim(src, out, start, end, duration, fast_copy)
        return done("video_trim", {"start": start, "end": end, "duration": duration}, [src], [out])

    @mcp.tool()
    def video_concat(inputs: list[str], transition: str = "none", transition_duration: float = 0.5,
                     transitions: Optional[list[str]] = None, width: Optional[int] = None,
                     height: Optional[int] = None, fps: Optional[float] = None, fit: str = "fit",
                     output: Optional[str] = None) -> dict[str, Any]:
        """Join clips in order, optionally with transitions (fade, dissolve, wipeleft, slideup, circleopen,
        zoomin, ... see list_operations('video')). transitions gives one per gap. Clips of different sizes
        are scaled to the first clip's size (or width/height) with fit or fill."""
        srcs = [res(p) for p in inputs]
        out = ws.output_path(output, stem=srcs[0].name, op="concat", ext=".mp4", inputs=srcs)
        V.concat(srcs, out, transition=transition, transition_duration=transition_duration, width=width,
                 height=height, fps=fps, fit=fit, transitions=transitions)
        return done("video_concat", {"transition": transition, "transitions": transitions}, srcs, [out])

    @mcp.tool()
    def video_speed(input: str, factor: float, keep_audio: bool = True, smooth_slowmo: bool = False,
                    output: Optional[str] = None) -> dict[str, Any]:
        """Change speed: 2 = twice as fast, 0.5 = slow motion. Audio keeps its pitch. smooth_slowmo
        interpolates new frames (slow to render, smoother result)."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op=f"speed{factor:g}x", ext=".mp4", inputs=[src])
        V.speed(src, out, factor, keep_audio, smooth_slowmo)
        return done("video_speed", {"factor": factor}, [src], [out])

    @mcp.tool()
    def video_reverse(input: str, output: Optional[str] = None) -> dict[str, Any]:
        """Play a clip backwards (video and audio). Clips must be under 2 minutes."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op="reverse", ext=".mp4", inputs=[src])
        V.reverse(src, out)
        return done("video_reverse", {}, [src], [out])

    @mcp.tool()
    def video_batch(inputs: list[str], operations: list[dict[str, Any]], output_folder: Optional[str] = None,
                    quality: int = 20, preset: str = "medium") -> dict[str, Any]:
        """Apply the same video_edit pipeline to many clips (glob patterns like 'inputs/*.mp4' allowed).
        Outputs go to outputs/ (or outputs/<output_folder>/)."""
        from . import video_extra as VX  # noqa: F401

        paths: list[Path] = []
        for pat in inputs:
            hits = sorted(glob.glob(str(ws.project_dir / pat))) if any(c in pat for c in "*?[") else []
            paths += [V.sdr_version(Path(h), ws.project_dir / "cache") for h in hits] if hits else [res(pat)]
        if not paths:
            raise MediaError("No input clips matched")
        outs, errors = [], []
        for src in paths:
            try:
                name = f"{output_folder}/{src.stem}.mp4" if output_folder else None
                out = ws.output_path(name, stem=src.name, op="batch", ext=".mp4", inputs=[src])
                out.parent.mkdir(parents=True, exist_ok=True)
                V.edit_video(src, out, operations, res, ws.tmp_file, crf=quality, preset=preset)
                outs.append(out)
            except MediaError as e:
                errors.append({"input": str(src), "error": str(e)[:300]})
        return done("video_batch", {"operations": operations}, paths, outs, errors=errors)

    @mcp.tool()
    def video_freeze_frame(input: str, time: float, duration: float = 2.0, output: Optional[str] = None) -> dict[str, Any]:
        """Hold the frame at `time` seconds for `duration` seconds (the classic freeze-frame / 'record scratch'),
        then carry on. Audio pauses (silence) during the hold."""
        from . import video_extra as VX

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="freeze", ext=".mp4", inputs=[src])
        VX.freeze_frame(src, out, time, duration)
        return done("video_freeze_frame", {"time": time, "duration": duration}, [src], [out])

    @mcp.tool()
    def video_loop(input: str, count: int = 2, duration: Optional[float] = None, boomerang: bool = False,
                   output: Optional[str] = None) -> dict[str, Any]:
        """Repeat a clip `count` times or until `duration` seconds. boomerang=true plays forward then backward
        (each forward+back pair is one loop)."""
        from . import video_extra as VX

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="boomerang" if boomerang else "loop", ext=".mp4", inputs=[src])
        VX.loop(src, out, count=count, duration=duration, boomerang=boomerang)
        return done("video_loop", {"count": count, "duration": duration, "boomerang": boomerang}, [src], [out])

    @mcp.tool()
    def video_speed_ramp(input: str, segments: list[dict[str, Any]], keep_audio: bool = True,
                         output: Optional[str] = None) -> dict[str, Any]:
        """Speed ramps: different speeds for different parts, e.g.
        [{"start": 2, "end": 3.5, "speed": 0.25}, {"start": 6, "end": 9, "speed": 3}].
        Gaps stay at normal speed. Audio keeps its pitch (keep_audio=false drops it)."""
        from . import video_extra as VX

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="ramp", ext=".mp4", inputs=[src])
        try:
            VX.speed_ramp(src, out, segments, keep_audio)
        except ValueError as e:  # pydantic validation of segments
            raise MediaError(f"Bad segments: {e}") from None
        return done("video_speed_ramp", {"segments": segments}, [src], [out])

    @mcp.tool()
    def video_thumbnails(input: str, count: int = 3, width: int = 1280) -> dict[str, Any]:
        """Pick the best-looking representative frames (sharp, typical of each part of the video) as JPGs,
        e.g. to choose a cover image or YouTube thumbnail base. width is a maximum; small videos aren't enlarged."""
        from . import video_extra as VX

        src = res(input)
        if not 1 <= count <= 50:
            raise MediaError("count goes from 1 to 50.")
        src_w = probe(src).get("width") or width
        outs = VX.best_thumbnails(src, ws.outputs_dir, src.stem, count=count, width=min(width, int(src_w)))
        return done("video_thumbnails", {"count": count}, [src], outs)

    @mcp.tool()
    def video_add_audio(video: str, audio: str, mode: str = "replace", audio_volume: float = 1.0,
                        video_volume: float = 1.0, start_at: float = 0, loop_audio: bool = False,
                        fade_in: float = 0, fade_out: float = 0, duck: bool = False, fit_music: bool = False,
                        output: Optional[str] = None) -> dict[str, Any]:
        """Add music/voice to a video. mode replace (swap the soundtrack) or mix (keep original sound).
        duck lowers the music whenever the original audio is loud (e.g. speech). Trimmed to the video length.
        fit_music=true first remixes the song on the beat so its real ending lands exactly at the video's end."""
        v, a = res(video), res(audio)
        out = ws.output_path(output, stem=v.name, op="audio", ext=".mp4", inputs=[v, a])
        if fit_music:
            from . import video_smart as VS

            room = float(probe(v).get("duration") or 0) - start_at
            if room <= 1:
                raise MediaError("The video is too short after start_at to fit the music.")
            fitted = ws.tmp_file(".wav")
            VS.fit_music(a, fitted, room)
            a = fitted
        V.add_audio(v, a, out, mode=mode, audio_volume=audio_volume, video_volume=video_volume, start_at=start_at,
                    loop_audio=loop_audio, fade_in=fade_in, fade_out=fade_out, duck=duck)
        return done("video_add_audio", {"mode": mode, "audio_volume": audio_volume}, [v, a], [out])

    @mcp.tool()
    def video_extract_audio(input: str, format: str = "wav", output: Optional[str] = None) -> dict[str, Any]:
        """Save a video's soundtrack as wav, mp3, m4a, flac, ogg or opus."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op="audio", ext="." + format.lstrip("."), inputs=[src])
        V.extract_audio(src, out)
        return done("video_extract_audio", {"format": format}, [src], [out])

    @mcp.tool()
    def video_extract_frames(input: str, count: Optional[int] = None, every_seconds: Optional[float] = None,
                             times: Optional[list[float]] = None, format: str = "png", width: Optional[int] = None,
                             output_folder: Optional[str] = None) -> dict[str, Any]:
        """Export stills: `count` evenly spaced frames, one every `every_seconds`, or at exact `times`."""
        src = res(input)
        folder = out_dir(output_folder or f"{src.stem}.frames")
        outs = V.extract_frames(src, folder, every_seconds=every_seconds, count=count, times=times, fmt=format, width=width)
        return done("video_extract_frames", {"count": count, "every_seconds": every_seconds, "times": times}, [src], outs,
                    folder=str(folder))

    @mcp.tool()
    def video_from_images(images: list[str], duration: float = 3.0, durations: Optional[list[float]] = None,
                          width: int = 1920, height: int = 1080, fps: float = 30, transition: str = "fade",
                          transition_duration: float = 0.6, ken_burns: Optional[str] = "auto", fit: str = "fill",
                          audio: Optional[str] = None, output: Optional[str] = None) -> dict[str, Any]:
        """Slideshow from photos with smooth Ken Burns motion (auto cycles zoom/pan; or zoom_in, zoom_out,
        pan_left, pan_right, pan_up, pan_down, null) and transitions between slides. Optional music."""
        srcs = [res(p) for p in images]
        aud = res(audio) if audio else None
        out = ws.output_path(output, stem=srcs[0].name, op="slideshow", ext=".mp4", inputs=srcs)
        V.slideshow(srcs, out, ws.tmp_file, duration=duration, durations=durations, width=width, height=height, fps=fps,
                    transition=transition, transition_duration=transition_duration, ken_burns=ken_burns, fit=fit, audio=aud)
        return done("video_from_images", {"duration": duration, "transition": transition}, srcs + ([aud] if aud else []), [out])

    @mcp.tool()
    def video_subtitles(input: str, srt: Optional[str] = None, cues: Optional[list[dict[str, Any]]] = None,
                        burn: bool = True, style: Optional[dict[str, Any]] = None,
                        output: Optional[str] = None) -> dict[str, Any]:
        """Add captions from an .srt file or cues [{start, end, text}]. burn=true draws them into the picture
        (style takes any text-op options: size, color, font, stroke_width, background, anchor, margin);
        burn=false adds a switchable subtitle track. Also writes the .srt next to the output."""
        src = res(input)
        if srt:
            cue_list = V.parse_srt(res(srt).read_text(encoding="utf-8", errors="replace"))
        elif cues:
            cue_list = cues
        else:
            raise MediaError("Give srt (path) or cues.")
        out = ws.output_path(output, stem=src.name, op="subtitled", ext=".mp4", inputs=[src])
        V.subtitles(src, out, cue_list, ws.tmp_file, res, burn=burn, style=style)
        srt_out = out.with_suffix(".srt")
        srt_out.write_text(V.to_srt(cue_list), encoding="utf-8")
        return done("video_subtitles", {"burn": burn, "cues": len(cue_list)}, [src], [out], srt=str(srt_out))

    @mcp.tool()
    def video_export(input: str, format: str = "mp4", width: Optional[int] = None, fps: Optional[float] = None,
                     quality: int = 20, start: Optional[float] = None, duration: Optional[float] = None,
                     output: Optional[str] = None, codec: Optional[str] = None,
                     hardware: str = "auto") -> dict[str, Any]:
        """Convert/compress for delivery: mp4 (H.264), webm (VP9), mov, mkv, or gif (high-quality palette).
        codec picks a delivery or mastering codec, like Premiere's or Resolve's render presets: h264, h265,
        h265_10bit, av1, vp9, prores_proxy, prores_lt, prores_422, prores_hq, prores_4444 (keeps transparency),
        prores_4444xq, dnxhr_lb, dnxhr_sq, dnxhr_hq, dnxhr_hqx, dnxhr_444, ffv1 (lossless archive). The file
        extension follows the codec when the format doesn't fit (ProRes and DNxHR go in .mov).
        HDR: hdr10 (PQ, for YouTube HDR, TVs, phones) and hlg (like iPhone HDR) write 10-bit Rec.2020 HEVC with
        the right HDR tags. HDR sources (iPhone HLG, HDR10) keep their full range; normal (SDR) video is placed at
        the standard HDR level for white (203 nits) so it sits correctly next to HDR clips.
        width scales (keeps ratio). quality is CRF (lower = bigger/better) for h264/h265/av1/vp9.
        hardware: auto (default: H.264/H.265/AV1 on the graphics card when one works, like Premiere's hardware
        encoding: Apple VideoToolbox, NVIDIA NVENC, Intel Quick Sync, AMD AMF; else CPU) | on | off (CPU,
        best quality per MB). The result says which encoder ran."""
        from . import hwaccel as HW

        HW.mode(hardware)
        src = res(input)
        if not codec and format.lower().lstrip(".") in ("mp4", "mov", "mkv", "m4v") and HW.mode(hardware) != "off" \
                and HW.pick("h264"):
            codec = "h264"
        if codec:
            key = V.resolve_codec(codec)
            if key in V.HDR_CODECS:
                src = ws.resolve_input(input)  # the original, not the normal-range working copy
            ext = V.codec_container(key, "." + format.lower().lstrip("."))
            if output and Path(output).suffix:
                ext = V.codec_container(key, Path(output).suffix.lower())
                output = str(Path(output).with_suffix(ext))
            out = ws.output_path(output, stem=src.name, op=key, ext=ext, inputs=[src])
            rep: dict[str, Any] = {}
            V.export_codec(src, out, key, width=width, fps=fps, crf=quality, start=start, duration=duration,
                           hardware=hardware, report=rep)
            return done("video_export", {"codec": key, "width": width}, [src], [out], codec=key, **rep)
        out = ws.output_path(output, stem=src.name, op="export", ext="." + format.lstrip("."), inputs=[src])
        V.export(src, out, width=width, fps=fps, crf=quality, start=start, duration=duration)
        return done("video_export", {"format": format, "width": width}, [src], [out])

    @mcp.tool()
    def video_detect_scenes(input: str, threshold: float = 0.3) -> dict[str, Any]:
        """Find shot changes. Returns scenes [{scene, start, end}] (threshold 0.2 = sensitive, 0.5 = only hard cuts)."""
        src = res(input)
        return {"scenes": V.detect_scenes(src, threshold)}

    @mcp.tool()
    def video_split(input: str, times: Optional[list[float]] = None, every: Optional[float] = None) -> dict[str, Any]:
        """Split a video into parts at the given times (seconds) or every N seconds."""
        src = res(input)
        outs = V.split(src, ws.outputs_dir, src.stem, times=times, every=every)
        return done("video_split", {"times": times, "every": every}, [src], outs)

    @mcp.tool()
    def video_stack(inputs: list[str], layout: str = "horizontal", height: int = 720, columns: int = 2,
                    output: Optional[str] = None) -> dict[str, Any]:
        """Show clips together: horizontal (side by side), vertical, or grid. Uses the first clip's audio."""
        srcs = [res(p) for p in inputs]
        out = ws.output_path(output, stem=srcs[0].name, op="stack", ext=".mp4", inputs=srcs)
        V.stack(srcs, out, layout, height, columns)
        return done("video_stack", {"layout": layout}, srcs, [out])

    @mcp.tool()
    def video_green_screen(foreground: str, background: str, color: Any = "#00ff00", similarity: float = 0.15,
                           blend: float = 0.08, output: Optional[str] = None) -> dict[str, Any]:
        """Key out a green (or any colour) screen and place the subject over a background image or video."""
        fg, bg = res(foreground), res(background)
        out = ws.output_path(output, stem=fg.name, op="keyed", ext=".mp4", inputs=[fg, bg])
        V.green_screen(fg, bg, out, color=color, similarity=similarity, blend=blend)
        return done("video_green_screen", {"color": color, "similarity": similarity}, [fg, bg], [out])

    @mcp.tool()
    def video_multicam(inputs: list[str], cuts: Optional[list[dict[str, Any]]] = None, mode: str = "auto",
                       every: float = 4.0, min_shot: float = 2.0, wide: Optional[int] = None,
                       offsets: Optional[list[float]] = None, audio_from: int = 1, max_offset: float = 60.0,
                       output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Multicam edit: line up 2-9 camera angles of the same moment by their sound (no clapperboard needed),
        then cut between them. Angles are numbered from 1 in the order given; angle 1 sets the clock, size and
        frame rate. cuts: [{"at": seconds, "angle": n}, ...] for your own edit, or mode "auto" (cut to whichever
        camera's own mic is loudest, which follows the speaker in podcasts and interviews; wide = angle to use
        when nobody stands out) or "cycle" (switch every `every` seconds). min_shot stops quick flips.
        audio_from: which angle's sound to keep. offsets: skip auto-sync, seconds each angle starts after angle 1.
        Returns the offsets found, a sync confidence per angle, and the shot list."""
        from . import multicam as MC

        srcs = [res(p) for p in inputs]
        out = ws.output_path(output, stem=srcs[0].name if srcs else "multicam", op="multicam", ext=".mp4",
                             inputs=srcs)
        r = MC.build(srcs, out, cuts=cuts, mode=mode, every=every, min_shot=min_shot, wide=wide, offsets=offsets,
                     audio_from=audio_from, max_offset=max_offset, crf=quality)
        res_ = done("video_multicam", {"angles": len(srcs), "mode": "cuts" if cuts else mode}, srcs, [out])
        res_["multicam"] = r
        weak = [i + 1 for i, c in enumerate(r["sync_confidence"]) if c is not None and c < 0.3]
        if weak:
            res_["note"] = (f"Sync is uncertain for angle(s) {weak}: check a frame, or pass offsets yourself.")
        return res_

    @mcp.tool()
    def video_cutout(input: str, mask: Any = None, box: Optional[list[float]] = None, background: Any = "transparent",
                     start: float = 0, end: Optional[float] = None, smooth: float = 0.5, spill: float = 0.0,
                     save_matte: bool = False, output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Rotoscope: cut a subject out of every frame of a video, no green screen needed.
        mask: what to keep, same format as image masks (default {"kind": "subject"}; also sky, color,
        luminance, shapes, or a list; add "invert": true to keep the background instead).
        box: [x, y, width, height] around the subject on the first frame; it's tracked through the shot so the
        automatic selection stays on that subject (strongly recommended for busy shots; use video_track or
        media_preview to find it). background: "transparent" (default; output .mov ProRes 4444 or .webm VP9 with
        alpha), a colour like "#000000", "blur" or "blur:40" (blurred original, like a portrait-mode video), or a
        picture or video path. smooth 0-0.95 steadies flickering edges. spill 0-1 removes colour fringes.
        save_matte also writes the black-and-white matte video, for track mattes in motion_render."""
        from . import roto as RO

        src = res(input)
        transparent = background in (None, "transparent", "none")
        ext = ".mov" if transparent else ".mp4"
        if output and transparent and Path(output).suffix.lower() == ".webm":
            ext = ".webm"
        out = ws.output_path(output, stem=src.name, op="cutout", ext=ext, inputs=[src])
        matte = ws.output_path(None, stem=src.name, op="matte", ext=".mp4", inputs=[src]) if save_matte else None
        stats = RO.cutout(src, out, mask=mask, box=box, background=background, start=start, end=end, smooth=smooth,
                          spill=spill, matte_out=matte, resolve=res, crf=quality)
        outs = [out] + ([matte] if matte else [])
        r = done("video_cutout", {"mask": mask, "box": box, "background": background, "smooth": smooth}, [src], outs)
        r["cutout"] = stats
        if stats["empty_frames"]:
            r["note"] = (f"{stats['empty_frames']} frames came out empty. Give box around the subject, or try "
                         "another mask (color or luminance keys work well on plain backdrops).")
        return r

    def expand(patterns: list[str]) -> list[Path]:
        paths: list[Path] = []
        for pat in patterns:
            hits = sorted(glob.glob(str(ws.project_dir / pat))) if any(c in pat for c in "*?[") else []
            paths += [V.sdr_version(Path(h), ws.project_dir / "cache") for h in hits] if hits else [res(pat)]
        return paths

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(ws.project_dir))
        except ValueError:
            return str(p)

    @mcp.tool()
    def video_jump_cut(input: str, silence_db: float = -35, min_silence: float = 0.4, padding: float = 0.12,
                       output: Optional[str] = None) -> dict[str, Any]:
        """Remove the pauses from talking-head / podcast / tutorial footage (automatic jump cuts). A pause is
        audio quieter than silence_db (try -30 for noisy rooms, -45 for very quiet ones) for at least min_silence
        seconds; padding keeps a little breathing room either side so words aren't clipped."""
        from . import video_smart as VS

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="jumpcut", ext=".mp4", inputs=[src])
        meta = VS.jump_cut(src, out, silence_db=silence_db, min_silence=min_silence, padding=padding)
        return done("video_jump_cut", {"silence_db": silence_db, "min_silence": min_silence}, [src], [out], **meta)

    @mcp.tool()
    def video_cut(input: str, remove: list[list[float]], output: Optional[str] = None) -> dict[str, Any]:
        """Cut sections out of a video and join the rest, e.g. remove=[[12.5, 14], [60, 75.2]] (seconds).
        Video and sound stay in sync. To keep just one part instead, use video_trim."""
        from . import video_smart as VS

        src = res(input)
        dur = float(probe(src).get("duration") or 0)
        keep = VS.keep_segments_from_removals(dur, remove)
        out = ws.output_path(output, stem=src.name, op="cut", ext=".mp4", inputs=[src])
        VS.keep_only(src, out, keep)
        return done("video_cut", {"remove": remove}, [src], [out])

    @mcp.tool()
    def video_montage(clips: list[str], music: str, beats_per_cut: int = 2, duration: Optional[float] = None,
                      width: int = 1920, height: int = 1080, fps: float = 30, transition: str = "none",
                      keep_clip_audio: bool = False, render: bool = True, output: Optional[str] = None) -> dict[str, Any]:
        """Auto-edit a montage that cuts on the music's beat: give clips/photos (glob patterns like
        'inputs/*.mp4' allowed) and a music track. beats_per_cut 1 = fast, 2 = normal, 4 = slow. Use
        width=1080,height=1920 for vertical. Returns the timeline JSON it built (tweak it and call
        timeline_render to adjust) and the rendered video."""
        from . import video_smart as VS

        paths = expand(clips)
        if not paths:
            raise MediaError("No clips matched")
        m = res(music)
        spec, meta = VS.montage_timeline(paths, m, beats_per_cut=max(1, beats_per_cut), duration=duration, width=width,
                                         height=height, fps=fps, transition=transition, keep_clip_audio=keep_clip_audio)
        for c in spec["clips"]:
            c["path"] = rel(Path(c["path"]))
        spec["audio"][0]["path"] = rel(m)
        result: dict[str, Any] = {"timeline": spec, **meta}
        if render:
            out = ws.output_path(output, stem="montage", op="render", ext=".mp4")
            T.render_timeline(spec, out, res, ws.tmp_file)
            result.update(done("video_montage", {"clips": clips, "music": music}, paths + [m], [out]))
        return result

    @mcp.tool()
    def video_audiogram(audio: str, image: Optional[str] = None, title: Optional[str] = None,
                        subtitle: Optional[str] = None, style: str = "wave", width: int = 1080, height: int = 1080,
                        color: Any = "#4fc3f7", background: Any = None, font: Optional[str] = None,
                        output: Optional[str] = None) -> dict[str, Any]:
        """Turn audio (podcast clip, song, voice note) into a shareable video with a moving visualiser:
        style wave | bars | line | spectrum, optional cover image (also used, blurred, as the background),
        title and subtitle. background: colour or gradient list when no image. 1080x1920 for Stories/TikTok."""
        from . import video_smart as VS

        a = res(audio)
        img = res(image) if image else None
        out = ws.output_path(output, stem=a.name, op="audiogram", ext=".mp4", inputs=[a])
        VS.audiogram(a, out, ws.tmp_file, image=img, title=title, subtitle=subtitle, style=style, width=width,
                     height=height, color=color, background=background, font=font)
        return done("video_audiogram", {"style": style}, [a] + ([img] if img else []), [out])

    @mcp.tool()
    def audio_transcribe(input: str, model: str = "small", language: Optional[str] = None,
                         max_words_per_caption: int = 7) -> dict[str, Any]:
        """Speech to text with timings for every word (audio or video). Saves an .srt captions file and a
        .json with word timings to outputs/. model: tiny (fastest) / base / small (good default) / medium /
        large-v3 (best). language like 'en' (auto-detected if omitted). Needs the optional transcribe extra;
        the model downloads once on first use. Use the words to find where things are said, cut with
        video_cut, or make captions."""
        import json as _json

        from . import speech as S

        src = res(input)
        r = S.transcribe(src, model=model, language=language)
        cues = S.caption_cues(r, max_words=max_words_per_caption)
        srt = ws.output_path(None, stem=src.name, op="transcript", ext=".srt", inputs=[src])
        srt.write_text(V.to_srt(cues), encoding="utf-8")
        js = srt.with_suffix(".json")
        js.write_text(_json.dumps(r, indent=1), encoding="utf-8")
        done("audio_transcribe", {"model": model}, [src], [srt, js])
        return {"ok": True, "language": r["language"], "text": r["text"][:20000], "segments": r["segments"][:400],
                "srt": str(srt), "words_json": str(js), "word_count": len(r["words"])}

    @mcp.tool()
    def edit_by_transcript(input: str, remove_fillers: bool = True, remove_phrases: Optional[list[str]] = None,
                           remove_repeats: bool = False, fillers: Optional[list[str]] = None,
                           transcript: Optional[str] = None, model: str = "small", language: Optional[str] = None,
                           preview_only: bool = False, output: Optional[str] = None,
                           quality: int = 18) -> dict[str, Any]:
        """Edit a video or recording by editing its words (like Descript): cut filler words (um, uh, er, hmm...),
        any phrases you list (every place they are said, e.g. ["you know", "sort of"]) and stutters
        (remove_repeats: "I I think" -> "I think"). Each cut takes the pause around the word with it.
        transcript = the words .json from audio_transcribe, to skip transcribing again. preview_only=true just
        returns what would be cut and the new text. fillers replaces the default filler list."""
        import json as _json

        from . import speech as S
        from . import video_smart as VS

        src = res(input)
        if transcript:
            data = _json.loads(res(transcript).read_text(encoding="utf-8"))
        else:
            data = S.transcribe(src, model=model, language=language)
        dur = float(probe(src).get("duration") or 0)
        plan = S.plan_text_cuts(data.get("words") or [], fillers=fillers, remove_fillers=remove_fillers,
                                phrases=remove_phrases, remove_repeats=remove_repeats, duration=dur)
        info = {"words_removed": plan["count"], "removed": plan["removed"], "cuts": plan["remove"][:200],
                "seconds_removed": round(sum(b - a for a, b in plan["remove"]), 2), "new_text": plan["text"][:20000]}
        if preview_only:
            return {"ok": True, **info}
        if not plan["remove"]:
            raise MediaError("Nothing to cut: none of those words are in the recording.")
        keep = VS.keep_segments_from_removals(dur, plan["remove"])
        ext = src.suffix if kind_of(src) == "audio" else ".mp4"
        out = ws.output_path(output, stem=src.name, op="text_edit", ext=ext, inputs=[src])
        VS.keep_only(src, out, keep, crf=quality)
        return done("edit_by_transcript", {"remove_fillers": remove_fillers, "remove_phrases": remove_phrases,
                                           "remove_repeats": remove_repeats}, [src], [out], **info)

    @mcp.tool()
    def video_auto_captions(input: str, style: str = "pop", model: str = "small", language: Optional[str] = None,
                            words_per_line: int = 3, highlight: Any = "#ffd93d", size: int = 86, y: Any = "78%",
                            font: Optional[str] = None, uppercase: bool = True,
                            output: Optional[str] = None) -> dict[str, Any]:
        """Transcribe the speech and burn captions in. style 'pop' = TikTok/Reels style, a few words at a time
        with the spoken word highlighted; 'subtitles' = classic lines at the bottom (faster). Also saves the
        .srt. Needs the optional transcribe extra (see audio_transcribe)."""
        from . import motion_extra as MXX  # noqa: F401
        from . import speech as S

        src = res(input)
        info = probe(src)
        if info.get("kind") != "video":
            raise MediaError(f"{src.name} is not a video")
        r = S.transcribe(src, model=model, language=language)
        if not r["words"] and not r["segments"]:
            raise MediaError("No speech found")
        out = ws.output_path(output, stem=src.name, op="captioned", ext=".mp4", inputs=[src])
        cues = S.caption_cues(r)
        if style == "subtitles" or not r["words"]:
            V.subtitles(src, out, cues, ws.tmp_file, res, burn=True,
                        style={"size": max(16, int(size * 0.6 * min(int(info.get("width") or 1920), int(info.get("height") or 1080)) / 1080)), **({"font": font} if font else {})})
        elif style == "pop":
            W, H = int(info.get("width") or 1920), int(info.get("height") or 1080)
            scene = M.template("word_captions", {"words": r["words"], "video": str(src), "width": W, "height": H,
                                                 "duration": float(info.get("duration") or 0),
                                                 "words_per_line": words_per_line, "highlight": highlight,
                                                 "size": size, "y": y, "font": font,
                                                 "uppercase": uppercase})
            scene["fps"] = float(info.get("fps") or 30)
            scene["background"] = {"video": str(src)}
            if info.get("has_audio"):
                scene["audio"] = {"path": str(src), "fade_out": 0}
            M.render(scene, out, res, ws.tmp_file)
        else:
            raise MediaError("style must be pop or subtitles")
        srt = out.with_suffix(".srt")
        srt.write_text(V.to_srt(cues), encoding="utf-8")
        return done("video_auto_captions", {"style": style, "model": model}, [src], [out], srt=str(srt),
                    transcript=r["text"][:4000])

    @mcp.tool()
    def audio_speak(text: str, voice: Optional[str] = None, rate: float = 1.0, format: str = "wav",
                    output: Optional[str] = None) -> dict[str, Any]:
        """Text to speech with the computer's own built-in voices (macOS 'say', Linux espeak-ng, Windows
        voices): quick voiceovers and scratch narration, no internet. rate 1 = normal. audio_voices lists voices."""
        from . import speech as S

        out = ws.output_path(output, stem="speech", op="tts", ext="." + format.lstrip("."))
        S.speak(text, out, ws.tmp_file, voice=voice, rate=rate)
        return done("audio_speak", {"voice": voice, "rate": rate, "chars": len(text)}, [], [out])

    @mcp.tool()
    def audio_voices() -> dict[str, Any]:
        """List the text-to-speech voices available on this computer (for audio_speak)."""
        from . import speech as S

        return {"engine": S.tts_engine(), "voices": S.list_voices()[:300]}

    @mcp.tool()
    def timeline_render(timeline: dict[str, Any], output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Render a full edit from one JSON timeline (like a video editor's timeline):
        {width, height, fps, fit, clips:[{path, start, end, duration (images), operations, transition,
        transition_duration, ken_burns, volume, mute, speed}], text:[{text, start, end, + text style}],
        overlays:[{path, start, end, anchor, width, opacity}], audio:[{path, start, volume, fade_in, fade_out,
        trim_start, duration, loop}], keep_clip_audio, duck_music, fade_in, fade_out, color_grade:[video ops]}.
        Clips can be videos or photos. list_operations('video') shows an example."""
        out = ws.output_path(output, stem="timeline", op="render", ext=".mp4")
        meta = T.render_timeline(timeline, out, res, ws.tmp_file, crf=quality)
        srcs = [res(c["path"]) for c in timeline.get("clips", [])]
        return done("timeline_render", {"timeline": timeline}, srcs, [out], **meta)

    # ================================================================ audio

    @mcp.tool()
    def audio_edit(input: str, operations: list[dict[str, Any]], start: Optional[float] = None,
                   end: Optional[float] = None, output: Optional[str] = None, format: Optional[str] = None) -> dict[str, Any]:
        """Edit audio (or a video's soundtrack) with a pipeline: volume, normalize (LUFS), fade, tempo,
        pitch (semitones), eq (bass/mid/treble/highpass/lowpass), denoise, echo (room/hall), compress,
        trim_silence, reverse, channels, sample_rate, lofi, reverb (room/hall/cathedral/plate), chorus, flanger,
        phaser, tremolo, vibrato, distortion (soft/hard/bitcrush), gate, limiter, deesser, stereo_widen, pan,
        autopan (8D), voice_enhance (one-click podcast polish), character (robot/underwater/megaphone/...),
        speed (tape-style speed+pitch), repair (declick/declip/dehum), remove_vocals (karaoke), leveler.
        Optional start/end trim. Output wav/mp3/m4a/flac/ogg."""
        src = res(input)
        ext = "." + format.lstrip(".") if format else (src.suffix if kind_of(src) == "audio" else ".wav")
        out = ws.output_path(output, stem=src.name, op="edit", ext=ext, inputs=[src])
        A.edit_audio(src, out, operations, start=start, end=end)
        return done("audio_edit", {"operations": operations, "start": start, "end": end}, [src], [out])

    @mcp.tool()
    def audio_batch(inputs: list[str], operations: list[dict[str, Any]], format: Optional[str] = None,
                    output_folder: Optional[str] = None) -> dict[str, Any]:
        """Apply the same audio_edit pipeline to many files (glob patterns like 'inputs/*.wav' allowed)."""
        paths: list[Path] = []
        for pat in inputs:
            hits = sorted(glob.glob(str(ws.project_dir / pat))) if any(c in pat for c in "*?[") else []
            paths += [Path(h) for h in hits] if hits else [res(pat)]
        outs, errors = [], []
        for src in paths:
            try:
                ext = "." + format.lstrip(".") if format else (src.suffix if kind_of(src) == "audio" else ".wav")
                name = f"{output_folder}/{src.stem}{ext}" if output_folder else None
                out = ws.output_path(name, stem=src.name, op="batch", ext=ext, inputs=[src])
                out.parent.mkdir(parents=True, exist_ok=True)
                A.edit_audio(src, out, operations)
                outs.append(out)
            except MediaError as e:
                errors.append({"input": str(src), "error": str(e)[:300]})
        return done("audio_batch", {"operations": operations}, paths, outs, errors=errors)

    @mcp.tool()
    def audio_noise_reduction(input: str, noise_start: Optional[float] = None, noise_end: Optional[float] = None,
                              reduction_db: float = 18, sensitivity: float = 2.0,
                              output: Optional[str] = None) -> dict[str, Any]:
        """Remove steady background noise (hiss, hum, fans, air-con, room tone) using a noise print, like
        Audition's Noise Reduction: give noise_start/noise_end (seconds) of a stretch with ONLY noise (e.g. the
        second before anyone speaks), or leave them out to learn the noise from the quietest parts. reduction_db
        = how far to turn the noise down (12-24 sounds natural); sensitivity 0.5-6 (higher removes more but can
        thin quiet speech). Works on audio files and on a video's sound (the picture is copied untouched).
        For clicks, clipping or mains hum use audio_edit's repair op; for quick light cleanup, its denoise op."""
        from . import noise_print as NP

        src = res(input)
        ext = src.suffix.lower() if src.suffix.lower() in (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".mp4", ".mov",
                                                           ".mkv", ".webm") else ".wav"
        out = ws.output_path(output, stem=src.name, op="denoised", ext=ext, inputs=[src])
        info = NP.reduce_noise(src, out, noise_start=noise_start, noise_end=noise_end, reduction_db=reduction_db,
                               sensitivity=sensitivity)
        return done("audio_noise_reduction", {"noise_start": noise_start, "noise_end": noise_end,
                                              "reduction_db": reduction_db}, [src], [out], **info)

    @mcp.tool()
    def audio_split_silence(input: str, silence_db: float = -40, min_silence: float = 0.5,
                            min_length: float = 0.3, format: str = "wav") -> dict[str, Any]:
        """Split a recording into separate files wherever there is a pause (e.g. one file per sentence,
        sound effect or song). Quieter than silence_db for at least min_silence seconds counts as a pause."""
        from . import audio_extra as AX

        src = res(input)
        outs = AX.split_on_silence(src, ws.outputs_dir, src.stem, silence_db, min_silence, min_length,
                                   "." + format.lstrip("."))
        return done("audio_split_silence", {"silence_db": silence_db}, [src], outs)

    @mcp.tool()
    def audio_loop(input: str, duration: float, fade_out: float = 2.0, output: Optional[str] = None) -> dict[str, Any]:
        """Repeat music or ambience until it lasts `duration` seconds, fading out at the end."""
        from . import audio_extra as AX

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="loop", ext=src.suffix if kind_of(src) == "audio" else ".wav", inputs=[src])
        AX.loop_to(src, out, duration, fade_out)
        return done("audio_loop", {"duration": duration}, [src], [out])

    @mcp.tool()
    def audio_cut(input: str, remove: list[list[float]], output: Optional[str] = None) -> dict[str, Any]:
        """Remove sections from audio, e.g. remove=[[3.2, 4.0], [10, 12.5]] cuts out those seconds (ums,
        mistakes, coughs) and joins the rest with tiny crossfades so there are no clicks."""
        from . import audio_extra as AX

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="cut", ext=src.suffix if kind_of(src) == "audio" else ".wav", inputs=[src])
        AX.remove_sections(src, out, remove)
        return done("audio_cut", {"remove": remove}, [src], [out])

    @mcp.tool()
    def audio_fit_length(input: str, duration: Optional[float] = None, video: Optional[str] = None,
                         output: Optional[str] = None) -> dict[str, Any]:
        """Remix a song to an exact length (like Audition's Remix): whole bars are cut from, or repeated in, the
        middle on the beat, and a tiny tempo nudge lands the real ending exactly on time. Give duration in
        seconds, or video to match that video's length. Falls back to a trim with fade-out for music without a
        steady beat."""
        from . import video_smart as VS

        src = res(input)
        if video:
            duration = float(probe(res(video)).get("duration") or 0)
        if not duration:
            raise MediaError("Give duration (seconds) or a video to match.")
        out = ws.output_path(output, stem=src.name, op=f"{duration:g}s", ext=src.suffix if src.suffix in (".wav", ".mp3", ".m4a", ".flac", ".ogg") else ".wav", inputs=[src])
        info = VS.fit_music(src, out, float(duration))
        return done("audio_fit_length", {"duration": duration}, [src], [out], **info)

    @mcp.tool()
    def audio_spectrogram(input: str, width: int = 1600, height: int = 600) -> Any:
        """SEE the frequencies over time (spectrogram) to spot hum, hiss, clipping or where sounds are.
        Saves a PNG and returns it as an image."""
        from . import audio_extra as AX

        src = res(input)
        out = ws.output_path(None, stem=src.name, op="spectrogram", ext=".png", inputs=[src])
        AX.spectrogram(src, out, width, height)
        done("audio_spectrogram", {}, [src], [out])
        im = Image.open(out).convert("RGB")
        im.thumbnail((1200, 1200))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return MCPImage(data=buf.getvalue(), format="jpeg")

    @mcp.tool()
    def audio_spectral_edit(input: str, selections: Optional[list[dict[str, Any]]] = None,
                            find_tones: bool = False, output: Optional[str] = None) -> dict[str, Any]:
        """Spectral editing, like Audition's spectral frequency display or iZotope RX: change one sound by its
        time AND pitch, leaving everything else alone. Look first with audio_spectrogram, then give
        selections: [{start, end (seconds), low_hz, high_hz, action, db}], where action is
        remove (turn the box down, db default -60), gain (db -80..+24), repair (paint out a short sound such as a
        cough, click, phone buzz or chair squeak, up to 2 s, rebuilding it from the sound around it) or keep_only
        (keep the box, turn the rest of that stretch down). Leave out start/end for the whole file and
        low_hz/high_hz for all pitches. soft_ms / soft_hz soften the edges (15 ms and 5% by default).
        find_tones=true: list steady pitches that sit above their surroundings all the way through (mains hum
        at 50/60 Hz and its multiples, a whine, a fridge) so they can be removed with narrow selections.
        Works on audio files and on the sound of videos (the picture is copied untouched)."""
        from . import spectral as SP

        src = res(input)
        if find_tones and not selections:
            return {"ok": True, "tones": SP.find_tones(src)}
        ext = src.suffix.lower() if src.suffix.lower() in (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".mp4", ".mov",
                                                           ".mkv", ".webm") else ".wav"
        out = ws.output_path(output, stem=src.name, op="spectral", ext=ext, inputs=[src])
        info = SP.edit(src, out, selections or [])
        if find_tones:
            info["tones_before"] = SP.find_tones(src)
        return done("audio_spectral_edit", {"selections": selections}, [src], [out], **info)

    @mcp.tool()
    def audio_mix(tracks: list[dict[str, Any]], duration: Optional[float] = None, output: Optional[str] = None,
                  master_operations: Optional[list[dict[str, Any]]] = None,
                  loudness: Optional[float] = None) -> dict[str, Any]:
        """Multitrack mixer, like Audition's multitrack view: tracks [{path, name, start (where it begins),
        volume (gain, or automation keyframes [{t, v} or {t, db}]), trim_start, duration, fade_in, fade_out,
        loop, operations (any audio_edit ops on this track: eq, compress, denoise, deesser, voice_enhance,
        reverb...), pan (-1 left .. 1 right), mute, solo, duck_under (another track's name: this track dips
        whenever that one plays, e.g. music under a voice), duck_db}]. master_operations run on the mix (the
        master bus); loudness = LUFS target (-14 web, -16 podcasts, -23 broadcast). A limiter prevents clipping."""
        srcs = [res(t["path"]) for t in tracks if isinstance(t, dict) and "path" in t]
        if not srcs:
            raise MediaError("Give at least one track with a path.")
        out = ws.output_path(output, stem=srcs[0].name, op="mix", ext=".wav", inputs=srcs)
        A.mix(tracks, out, res, duration=duration, master_operations=master_operations, loudness=loudness)
        return done("audio_mix", {"tracks": tracks, "loudness": loudness}, srcs, [out])

    @mcp.tool()
    def audio_concat(inputs: list[str], crossfade: float = 0, output: Optional[str] = None) -> dict[str, Any]:
        """Join audio files end to end, optionally crossfading (seconds)."""
        srcs = [res(p) for p in inputs]
        out = ws.output_path(output, stem=srcs[0].name, op="concat", ext=".wav", inputs=srcs)
        A.concat(srcs, out, crossfade)
        return done("audio_concat", {"crossfade": crossfade}, srcs, [out])

    @mcp.tool()
    def audio_generate(kind: str = "tone", duration: float = 3.0, frequency: float = 440, volume: float = 0.5,
                       output: Optional[str] = None) -> dict[str, Any]:
        """Generate audio: tone (sine at frequency Hz), silence, white_noise, pink_noise, brown_noise."""
        out = ws.output_path(output, stem=kind, op="generated", ext=".wav")
        A.generate(out, kind, duration, frequency, volume)
        return done("audio_generate", {"kind": kind, "duration": duration}, [], [out])

    @mcp.tool()
    def audio_analyze(input: str, silence_db: float = -40, min_silence: float = 0.5) -> dict[str, Any]:
        """Measure loudness (integrated LUFS, true peak, range), volume, and find silent sections."""
        return A.analyze(res(input), silence_db, min_silence)

    @mcp.tool()
    def audio_beats(input: str, sensitivity: float = 1.5) -> dict[str, Any]:
        """Estimate beat/onset times (seconds) so cuts can land on the music."""
        times = A.beats(res(input), sensitivity)
        bpm = None
        if len(times) > 3:
            import numpy as np

            iv = np.diff(times)
            med = float(np.median(iv))
            bpm = round(60 / med, 1) if med > 0 else None
        return {"beats": times, "count": len(times), "estimated_bpm": bpm}

    @mcp.tool()
    def audio_waveform(input: str, width: int = 1600, height: int = 300, color: str = "#4fc3f7",
                       output: Optional[str] = None) -> dict[str, Any]:
        """Draw the audio waveform as a PNG."""
        src = res(input)
        out = ws.output_path(output, stem=src.name, op="waveform", ext=".png", inputs=[src])
        A.waveform(src, out, width, height, color)
        return done("audio_waveform", {}, [src], [out])

    @mcp.tool()
    def video_auto_reframe(input: str, aspect: str = "9:16", width: Optional[int] = None,
                           height: Optional[int] = None, follow: str = "auto", smoothness: float = 1.0,
                           output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Turn a landscape video into a vertical one (or the other way round) with a crop that follows the
        action, like a camera operator: it tracks people and movement, glides smoothly inside each shot and
        jumps only at scene cuts. follow: auto | people | motion | center. smoothness = seconds of smoothing
        (higher = calmer camera). width/height set the output size (e.g. width 1080 for 1080x1920).
        For a fixed crop or a blurred background instead, use video_edit's reframe op."""
        from . import reframe_track as RT

        src = res(input)
        out = ws.output_path(output, stem=src.name, op="reframed", ext=".mp4", inputs=[src])
        info = RT.auto_reframe(src, out, ws.tmp_file, aspect=aspect, width=width, height=height,
                               smoothness=smoothness, follow=follow, crf=quality)
        return done("video_auto_reframe", {"aspect": aspect, "follow": follow, "smoothness": smoothness}, [src],
                    [out], tracking=info)

    @mcp.tool()
    def video_analyze(input: str, focus: str = "auto", buckets: int = 40) -> dict[str, Any]:
        """Understand a long video without watching it: interest over time (movement + loudness), shot
        changes, the 5 peak moments and the quiet stretches, in `buckets` time slices. Use it to plan cuts, pick
        thumbnails (video_extract_frames at the peaks) or check pacing. focus: auto | action | loud | speech."""
        from . import highlights as HL

        src = res(input)
        return {"ok": True, **HL.timeline_summary(HL.signals(src), max(5, min(200, buckets)), focus)}

    @mcp.tool()
    def video_highlights(input: str, duration: float = 30, segment: float = 3.0, focus: str = "auto",
                         output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Make a highlight reel / trailer: picks the best `segment`-second moments (most movement and sound,
        a bit of every shot) up to `duration` seconds in total, keeps them in story order and cuts on quiet
        points so words aren't chopped. focus: auto | action | loud | speech. Returns the chosen time spans."""
        from . import highlights as HL
        from . import video_smart as VS

        src = res(input)
        sig = HL.signals(src)
        spans = HL.pick_highlights(sig, duration, segment, focus)
        out = ws.output_path(output, stem=src.name, op="highlights", ext=".mp4", inputs=[src])
        VS.keep_only(src, out, spans, crf=quality)
        return done("video_highlights", {"duration": duration, "segment": segment, "focus": focus}, [src], [out],
                    segments=[[a, b] for a, b in spans])

    VIDEO_TARGETS = {
        "youtube": (1920, 1080), "youtube_shorts": (1080, 1920), "shorts": (1080, 1920), "tiktok": (1080, 1920),
        "reels": (1080, 1920), "instagram_story": (1080, 1920), "instagram_reels": (1080, 1920),
        "instagram_feed": (1080, 1350), "instagram_portrait": (1080, 1350), "square": (1080, 1080),
        "instagram_square": (1080, 1080), "x": (1920, 1080), "twitter": (1920, 1080), "linkedin": (1920, 1080),
        "facebook_feed": (1080, 1350), "landscape_720": (1280, 720),
    }

    @mcp.tool()
    def video_export_social(input: str, targets: Optional[list[str]] = None, reframe: str = "auto",
                            loudness: Optional[float] = -14, quality: int = 20,
                            output_folder: Optional[str] = None) -> dict[str, Any]:
        """One video -> a version for every platform, sized right and at the loudness the platforms play back
        at (-14 LUFS; None keeps the sound as it is). targets: youtube, shorts, tiktok, reels, instagram_story,
        instagram_feed (4:5), square, x, linkedin, facebook_feed, or 'WIDTHxHEIGHT'. Default: youtube, shorts,
        instagram_feed, square. reframe for other shapes: auto (crop follows the action), blur (whole frame over
        a blurred fill), crop (centre) or pad (bars). Targets of the same size share one file."""
        from . import reframe_track as RT

        if reframe not in ("auto", "blur", "crop", "pad"):
            raise MediaError("reframe must be auto, blur, crop or pad.")
        src = res(input)
        info = probe(src)
        W, H = int(info.get("width") or 0), int(info.get("height") or 0)
        if not W:
            raise MediaError(f"{src.name} has no video.")
        sizes: dict[tuple[int, int], list[str]] = {}
        for t in targets or ["youtube", "shorts", "instagram_feed", "square"]:
            key = str(t).lower().strip()
            if key in VIDEO_TARGETS:
                size = VIDEO_TARGETS[key]
            else:
                try:
                    a, b = (int(v) for v in key.split("x"))
                    size = (V.even(a), V.even(b))
                except ValueError:
                    raise MediaError(f"Unknown target {t!r}. Use {', '.join(VIDEO_TARGETS)} or 'WIDTHxHEIGHT'.") from None
            sizes.setdefault(size, []).append(key)
        folder = out_dir(output_folder) if output_folder else ws.outputs_dir
        af = f"loudnorm=I={loudness}:TP=-1.5:LRA=11" if loudness is not None else None
        made, outs = [], []
        for (tw, th), names in sizes.items():
            label = names[0] if len(names) == 1 else f"{tw}x{th}"
            out = ws.output_path(str(folder / f"{src.stem}_{label}.mp4"), stem=src.name, op=label, ext=".mp4",
                                 inputs=[src])
            same = abs(tw / th - W / H) < 0.01
            if not same and reframe == "auto":
                RT.auto_reframe(src, out, ws.tmp_file, aspect=f"{tw}:{th}", width=tw, crf=quality, audio_filter=af)
            else:
                ops: list[dict[str, Any]] = ([{"op": "resize", "width": tw, "height": th, "mode": "fill"}] if same else
                                             [{"op": "reframe", "width": tw, "height": th, "mode": reframe}])
                if af and info.get("has_audio"):
                    ops.append({"op": "normalize_audio", "target_lufs": loudness})
                V.edit_video(src, out, ops, res, ws.tmp_file, crf=quality)
            outs.append(out)
            made.append({"file": str(out), "size": f"{tw}x{th}", "for": names})
        done("video_export_social", {"targets": targets, "reframe": reframe, "loudness": loudness}, [src], outs)
        return {"ok": True, "exports": made}

    # ================================================================ colour (LUTs)

    @mcp.tool()
    def lut_create(operations: list[dict[str, Any]], size: int = 33, output: Optional[str] = None) -> dict[str, Any]:
        """Bake a colour look into a .cube LUT that works in Premiere, Resolve, Final Cut, OBS, phones and in
        image_edit / video_edit ({op: 'lut', path}). operations = photo colour ops (adjust, curves, levels, filter,
        hsl, split_tone, channel_mixer, gradient_map, white_balance with fixed values...). Ops that look at
        neighbours or position (blur, vignette, grain, crop) are refused. size 17/33/65."""
        from . import lut_tools as L

        out = ws.output_path(output, stem="look", op="lut", ext=".cube")
        L.write_cube(L.lut_from_ops(operations, res, size), out)
        return done("lut_create", {"operations": operations, "size": size}, [], [out])

    @mcp.tool()
    def lut_from_example(before: str, after: str, size: int = 33, output: Optional[str] = None) -> dict[str, Any]:
        """Learn a .cube LUT from two versions of the same photo or video frame: the original and a colour-graded
        copy (same framing, e.g. edited in another app). Then apply that grade anywhere with {op: 'lut', path}."""
        from . import lut_tools as L
        import numpy as np

        b, a = res(before), res(after)
        with I.load_image(b) as ib, I.load_image(a) as ia:
            ib, ia = ib.convert("RGB"), ia.convert("RGB")
            if ib.size != ia.size:
                ia = ia.resize(ib.size, Image.LANCZOS)
            ib.thumbnail((800, 800))
            ia = ia.resize(ib.size, Image.LANCZOS)
            arr_b = np.asarray(ib, np.float32) / 255.0
            arr_a = np.asarray(ia, np.float32) / 255.0
        out = ws.output_path(output, stem=b.name, op="lut", ext=".cube", inputs=[b, a])
        L.write_cube(L.lut_from_example(arr_b, arr_a, size), out)
        return done("lut_from_example", {"size": size}, [b, a], [out])

    @mcp.tool()
    def color_match(input: str, reference: str, strength: float = 0.8, match_contrast: bool = True,
                    save_lut: bool = False, output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Make a photo or video take on the colours of a reference photo or video (shot matching: same warmth,
        tint, brightness and contrast). For videos, frames are sampled across both clips. strength 0-1.
        match_contrast=false keeps the shot's own contrast. save_lut=true also saves the grade as a .cube."""
        from . import lut_tools as L

        src, ref = res(input), res(reference)
        lut = L.color_match_lut(L.sample_pixels(src, ws.tmp_file), L.sample_pixels(ref, ws.tmp_file),
                                33, strength, match_contrast)
        outs = []
        if kind_of(src) == "image":
            out = ws.output_path(output, stem=src.name, op="matched", ext=src.suffix or ".png", inputs=[src, ref])
            L.apply_lut_to_image(src, lut, out)
            outs.append(out)
            cube = ws.tmp_file(".cube")
            L.write_cube(lut, cube)
        else:
            out = ws.output_path(output, stem=src.name, op="matched", ext=".mp4", inputs=[src, ref])
            cube = L.write_cube(lut, ws.tmp_file(".cube"))
            L.apply_lut_to_video(src, cube, out, res, ws.tmp_file, crf=quality)
            outs.append(out)
        if save_lut:
            keep = ws.output_path(None, stem=src.name, op="match", ext=".cube", inputs=[src])
            shutil.copyfile(cube, keep)
            outs.append(keep)
        return done("color_match", {"reference": reference, "strength": strength,
                                    "match_contrast": match_contrast}, [src, ref], outs)

    # ================================================================ motion graphics

    @mcp.tool()
    def motion_render(scene: dict[str, Any], output: Optional[str] = None, quality: int = 18) -> dict[str, Any]:
        """Render a keyframed motion-graphics scene (After Effects-style) to video. Scene JSON:
        {width, height, fps, duration, background (colour | {gradient:[..]} | {image} | {video}), transparent,
        layers:[{type: text|rect|ellipse|line|image|video|counter|polygon|ring|arrow|path|particles, start, end, x, y (px or '50%'), anchor_point,
        text/size/color/font/bold/stroke..., width/height/radius, scale, rotation, opacity, blur,
        in:{preset, duration}, out:{preset, duration}, animate:{prop:[{t, v, ease}] or an expression}, blend_mode,
        drop_shadow:{color, offset, blur}, glow:{color, radius, strength},
        operations: [photo ops on this layer, any number keyframed {"keyframes":[{t,v}]}] (effects, like After
        Effects' effect stack), mask: mask or list in the layer's own px/'%' (keyframes allowed),
        name + matte:{layer: other layer's name, mode: alpha|alpha_inverted|luma|luma_inverted} (track matte; the
        matte layer itself is hidden)}], audio}.
        Video layers make this a multi-track editor: path, width/height, fit fill|contain|stretch, source_start
        (in-point in the source), speed, loop, audio:true + volume + audio_fade_in/out to hear the clip's sound
        (mixed with the scene's audio). Pin a layer to a moving object with video_track's keyframes in
        animate x/y (t from the layer start).
        counter = animated number; polygon = shapes/stars; ring = progress ring; arrow/path = lines that draw on
        (animate progress 0-1); particles = confetti/snow/sparkles/bubbles/embers/rain/hearts.
        Expressions (like After Effects'): animate:{prop: "wiggle(2, 20)"} or {prop: {"keyframes": [...],
        "expression": "loop_out('pingpong')"}}. Names: time, value (the keyframed/plain value now), frame, fps,
        index, width, height; functions wiggle(freq, amount, octaves), loop_out/loop_in(cycle|pingpong|offset|
        continue|hold), linear/ease/ease_in/ease_out(t, t0, t1, v0, v1), value_at(t), random(a, b), noise(x),
        clamp, sin, cos, sqrt, abs, min, max and other maths. Values like position can be lists: value + [10, 0].
        See list_operations('motion') for every option, presets and easings. Output .mp4, .mov/.webm (transparent) or .gif."""
        out = ws.output_path(output, stem="motion", op="render", ext=".mp4")
        M.render(scene, out, res, ws.tmp_file, crf=quality)
        return done("motion_render", {"scene": scene}, [], [out])

    @mcp.tool()
    def motion_preview(scene: dict[str, Any], time: float = 1.0, max_size: int = 960) -> Any:
        """Render ONE frame of a motion scene at `time` seconds and return it as an image, to check layout
        and timing before a full render."""
        im = M.render_frame(scene, time, res).convert("RGB")
        im.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return MCPImage(data=buf.getvalue(), format="jpeg")

    @mcp.tool()
    def node_composite(comp: dict[str, Any], output: Optional[str] = None, quality: int = 18,
                       preview_time: Optional[float] = None, preview_node: Optional[str] = None,
                       max_size: int = 960) -> Any:
        """Node-based compositing, like DaVinci Resolve's Fusion page or Nuke: name nodes, wire them by name,
        and render the output node for every frame. Comp JSON: {width, height, fps, duration (left out = the
        longest video, or a still when there is no video), nodes: {name: node}, output: name}.
        Node types:
        media {path, fit fill|contain|stretch|none, source_start, loop} (image or video);
        color {color} (a solid);
        effect {input, operations: [any photo op, keyframes allowed]} (e.g. chroma_key, adjust, blur, lut,
        aces_transform);
        transform {input, x, y (px or '%'), scale, scale_x, scale_y, rotation, opacity} (keyframes allowed);
        merge {background, foreground, blend normal|multiply|screen|overlay|add|..., opacity, mask (a node used
        as a matte), mask_channel alpha|luma, mask_invert};
        matte {input, matte, channel alpha|luma, invert} (set one node's transparency from another);
        mask {input, mask: shape mask(s) as in photo masks, invert};
        blur_matte {input, radius} (soften the alpha edge).
        One node can feed many others, so a key or a matte made once can be used in several branches.
        Any number can be keyframed or an expression, as in video_grade.
        preview_time renders ONE frame (of preview_node, or the output) and returns it as an image.
        Output .mp4, .mov/.webm (keeps transparency) or .png for a still."""
        if preview_time is not None:
            tmp = ws.tmp_file(".jpg")
            NODES.preview(comp, tmp, res, float(preview_time), preview_node)
            im = Image.open(tmp)
            im.thumbnail((max_size, max_size))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=85)
            return MCPImage(data=buf.getvalue(), format="jpeg")
        ext = ".mp4" if comp.get("duration") or any(
            isinstance(n, dict) and n.get("type") == "media" and not str(n.get("path", "")).lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".avif"))
            for n in (comp.get("nodes") or {}).values()) else ".png"
        out = ws.output_path(output, stem="comp", op="nodes", ext=ext)
        info = NODES.render(comp, out, res, crf=quality)
        return done("node_composite", {"comp": comp, **info}, [], [out])

    @mcp.tool()
    def motion_template(name: str, params: Optional[dict[str, Any]] = None, render: bool = True,
                        output: Optional[str] = None) -> dict[str, Any]:
        """Ready-made animations: title_card {title, subtitle}, lower_third {name, role, transparent},
        kinetic_text {text | words}, typewriter {text}, countdown {from}, logo_reveal {logo, tagline},
        quote {text, author}, end_card {title, button}, stat_counter {value, label, prefix, suffix | stats: [...]},
        subscribe {button, title}, progress {value 0-100, kind ring|bar, label}, callout {text, target_x, target_y,
        label_x, label_y}, glitch_title {title, subtitle}, celebration {title, subtitle} (confetti),
        news_ticker {items, label}, word_captions {text, words_per_second | srt} (TikTok-style, spoken word
        highlighted), shape_burst {title | logo}. Common params: width, height, duration, style
        (dark, light, neon, cinematic, sakura), accent, font, video (play over a video background).
        callout, news_ticker and word_captions render transparent (.mov) unless given a video/background, ready
        to place over footage with video_edit's overlay op. Returns the scene JSON (edit it and call motion_render for
        custom versions) and, if render=true, the rendered video."""
        scene = M.template(name, {**(params or {}), "_resolve": res})
        result: dict[str, Any] = {}
        if render:
            ext = ".mov" if scene.get("transparent") else ".mp4"
            out = ws.output_path(output, stem=name, op="template", ext=ext)
            M.render(scene, out, res, ws.tmp_file)
            result.update(done("motion_template", {"name": name, "params": params}, [], [out]))
        result["scene"] = scene
        return result

    # ================================================================ recipes (MCP prompts)
    # In Claude Code these appear as slash commands, e.g. /mcp__ai-media-toolkit__talking_head_cleanup

    @mcp.prompt()
    def talking_head_cleanup(video: str, vertical: bool = True) -> str:
        """Clean up a talking-head / tutorial video: cut pauses, polish voice, captions, optional vertical."""
        return (f"Edit {video} with the ai-media-toolkit tools. 1) video_jump_cut to remove pauses, then "
                "edit_by_transcript to cut filler words like um and uh (skip if transcription isn't installed). "
                "2) Preview it with "
                "media_preview. 3) video_extract_audio, audio_edit with voice_enhance, then video_add_audio "
                "(mode replace) to put the polished voice back. "
                + ("4) video_auto_reframe aspect 9:16 width 1080, so the crop follows the speaker. " if vertical else "")
                + "Then video_auto_captions style pop on the latest version (if transcription isn't installed, say so "
                "and skip). Show me a preview of each result and tell me the before and after length.")

    @mcp.prompt()
    def social_pack(image: str, text: str = "") -> str:
        """Turn one photo into posts for every platform."""
        return (f"Using ai-media-toolkit: auto_enhance {image}, then image_export_sizes with mode smart_crop for "
                "instagram_square, instagram_portrait, instagram_story, youtube_thumbnail, x_post and linkedin_post"
                + (f", then add the text '{text}' to each with a readable shadow" if text else "")
                + ". Show me an image_grid of all of them.")

    @mcp.prompt()
    def podcast_clip(audio: str, title: str = "", cover: str = "") -> str:
        """Make a shareable audiogram clip from a podcast or voice recording."""
        return (f"Using ai-media-toolkit: audio_edit {audio} with voice_enhance, then video_audiogram with style "
                f"bars, 1080x1920" + (f", title '{title}'" if title else "") + (f", image {cover}" if cover else "")
                + ". Preview a frame and tell me the length.")

    @mcp.prompt()
    def beat_montage(clips: str, music: str, vertical: bool = False) -> str:
        """Cut a montage of clips to the beat of a song."""
        size = "width 1080, height 1920" if vertical else "width 1920, height 1080"
        return (f"Using ai-media-toolkit: video_montage with clips {clips}, music {music}, beats_per_cut 2, {size}. "
                "Preview the result. If cuts feel too fast or slow, change beats_per_cut and render again.")

    @mcp.prompt()
    def product_photos(folder: str = "inputs/*.jpg", logo: str = "") -> str:
        """Batch-edit product photos to a clean, consistent look."""
        return (f"Using ai-media-toolkit image_batch on {folder}: white_balance (gray_world, strength 0.6), auto_enhance, crop aspect 4:5, "
                "sharpen lightly" + (f", watermark with path {logo} at 0.8 opacity" if logo else "")
                + ". Then image_grid the results so I can compare them.")

    return mcp


def _grid(ims: list[Image.Image], labels: list[str], columns: int, max_width: int) -> Image.Image:
    cw = max(1, max_width // columns)
    cells = []
    for im in ims:
        im = im.copy()
        im.thumbnail((cw, cw))
        cells.append(im)
    ch = max(c.height for c in cells)
    rows = (len(cells) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cw, rows * (ch + 28)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    font = load_font(None, 18)
    for k, (c, lab) in enumerate(zip(cells, labels)):
        r, col = divmod(k, columns)
        x, y = col * cw + (cw - c.width) // 2, r * (ch + 28)
        sheet.paste(c, (x, y))
        d.text((col * cw + 6, y + ch + 4), lab, fill=(230, 230, 230), font=font)
    return sheet


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="AI Media Toolkit MCP server")
    ap.add_argument("--workspace", help="workspace folder (default: $AI_MEDIA_WORKSPACE or ~/AIMediaWorkspace)")
    ap.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    ap.add_argument("--check", action="store_true", help="print a dependency check and exit")
    a = ap.parse_args()
    ws = Workspace(a.workspace) if a.workspace else Workspace()
    if a.check:
        t = find_tools()
        print(f"ai-media-toolkit {__version__}\nworkspace: {ws.root}\nffmpeg: {t.ffmpeg}\nffprobe: {t.ffprobe}\n"
              f"font: {find_font(None)}")
        sys.exit(0 if t.ffmpeg and t.ffprobe else 1)
    build_server(ws).run(a.transport)


if __name__ == "__main__":
    main()
