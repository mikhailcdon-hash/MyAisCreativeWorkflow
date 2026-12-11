# AI Media Toolkit

A photo, video, audio and motion-graphics editor with **no user interface**, built to be driven by an AI.
You add it to Claude (or any MCP client) as an MCP server, then just ask:

> "Crop these product shots to 4:5, warm them up and put the logo bottom-right."
> "Cut the first 3 seconds of interview.mp4, add the music under it at 30% and burn in these captions."
> "Make a 5-second animated title card that says SPRING DROP."

Think of it as Photoshop, Premiere, After Effects and Audition rolled into 44 tools, with
plain JSON inputs instead of menus and sliders.

## Why it's built for AIs

- **Typed, documented parameters.** Every tool and every operation has a JSON schema, so the AI knows
  exactly what it can pass. `list_operations` lists all of them.
- **Pipelines, not clicks.** One call can apply a whole stack of edits:
  `operations: [{"op": "crop", "aspect": "4:5"}, {"op": "adjust", "contrast": 1.1}, {"op": "text", ...}]`.
- **The AI can see its work.** `media_preview` returns a real image (a photo, a contact sheet of video
  frames, or a waveform), and `motion_preview` renders a single frame of an animation.
- **Nothing gets destroyed.** Originals are never touched. Every result is a new file in the project's
  `outputs/` folder, a name is never overwritten (`photo-2.jpg` is used instead), and every call is
  written to the project's `history.jsonl`.
- **Clear errors.** A bad parameter comes back with a message that says what was wrong and what's allowed.

## What it can do

| Area | Tools |
|---|---|
| Workspace | `workspace_info`, `project_open`, `media_list`, `media_import`, `media_probe`, `media_preview`, `history`, `list_operations`, `doctor` |
| Photos | `image_edit`, `image_batch`, `image_create`, `image_composite`, `image_grid`, `image_remove_background`, `image_convert`, `image_analyze`, `image_compare` |
| Video | `video_edit`, `video_trim`, `video_concat` (with transitions), `video_speed`, `video_reverse`, `video_add_audio` (replace, mix or duck), `video_extract_audio`, `video_extract_frames`, `video_from_images` (Ken Burns slideshows), `video_subtitles`, `video_export` (mp4, webm, mov, mkv, gif), `video_detect_scenes`, `video_split`, `video_stack`, `video_green_screen`, `timeline_render` |
| Audio | `audio_edit`, `audio_mix`, `audio_concat`, `audio_generate`, `audio_analyze` (LUFS, peaks, silence), `audio_beats`, `audio_waveform` |
| Motion graphics | `motion_render` (keyframed scenes), `motion_preview`, `motion_template` |

**Photo operations (28):** crop, resize, rotate, flip, pad, round_corners, adjust, levels, curves,
auto_enhance, color_balance, filter (looks), lut (.cube files), blur (gaussian, box, motion, tilt-shift),
sharpen, denoise, vignette, grain, pixelate, stylize, chroma_key, opacity, text, shape, gradient,
overlay (with blend modes), remove_background, trim.

**Video operations (23):** crop, resize, rotate, flip, adjust, color_balance, filter, curves, lut, blur,
sharpen, denoise, vignette, grain, pixelate, stabilize, fade, fps, text, overlay, volume, mute,
normalize_audio. Transitions include fade, dissolve, wipes, slides, circleopen and the rest of FFmpeg's xfade set.

**Audio operations (14):** volume, normalize, fade, tempo, pitch, eq, denoise, echo, compress,
trim_silence, reverse, channels, sample_rate, lofi.

**Motion graphics:** text, shapes, images and video layers with keyframes on position, scale, rotation,
opacity, colour, blur and text reveal; 14 easing curves; 13 in/out presets (fade, slides, pop, zoom, blur, typewriter, spin, drop, wipe);
transparent output (.mov ProRes 4444 or .webm) for overlays. Templates: `title_card`, `lower_third`,
`kinetic_text`, `typewriter`, `countdown`, `logo_reveal`, `quote`, `end_card`, in five styles
(`dark`, `light`, `neon`, `cinematic`, `sakura`).

## Install

You need **Python 3.10+** and **FFmpeg**.

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg
```

Then install the toolkit from this repo:

```bash
git clone https://github.com/mikhailcdon-hash/ai-media-toolkit.git
cd ai-media-toolkit
pipx install .            # or: uv tool install .   or: pip install .
```

Check everything is found:

```bash
ai-media-toolkit --check
```

Optional AI background removal (downloads a ~170 MB model the first time it runs):

```bash
pipx install ".[ai]"      # without it, remove_background uses a simple edge-colour method
```

## Add it to Claude

**Claude Code**

```bash
claude mcp add --scope user ai-media-toolkit -- ai-media-toolkit
```

Or drop [`examples/mcp.json`](examples/mcp.json) into a project as `.mcp.json`.

**Claude Desktop**: open Settings → Developer → Edit Config and add the block from
[`examples/claude_desktop_config.json`](examples/claude_desktop_config.json), then restart Claude Desktop.
If Claude Desktop can't find the command, use the full path that `which ai-media-toolkit` prints.

Any other MCP client works the same way: run `ai-media-toolkit` over stdio
(`--transport streamable-http` or `sse` is also available).

## Where files go

```
~/AIMediaWorkspace/                  (change with AI_MEDIA_WORKSPACE or --workspace)
  projects/
    default/
      inputs/        files copied in with media_import
      outputs/       every result
      tmp/           scratch, cleaned after each call
      history.jsonl  log of every edit
```

Inputs can be any path on the computer; they are read, never changed. Outputs must stay inside the
workspace unless you set `AI_MEDIA_ALLOW_ANY_OUTPUT=1`. If FFmpeg lives somewhere unusual, set
`AI_MEDIA_FFMPEG` and `AI_MEDIA_FFPROBE`.

## Examples

A photo edit:

```json
{
  "input": "inputs/product.jpg",
  "operations": [
    {"op": "crop", "aspect": "4:5"},
    {"op": "auto_enhance"},
    {"op": "filter", "name": "warm", "strength": 0.6},
    {"op": "vignette", "strength": 0.3},
    {"op": "text", "text": "NEW IN", "size": 96, "bold": true, "anchor": "top_left", "shadow": true},
    {"op": "overlay", "path": "inputs/logo.png", "anchor": "bottom_right", "width": 160, "opacity": 0.9}
  ],
  "output": "product_post.jpg"
}
```

A full video edit in one call: see [`examples/timelines/promo.json`](examples/timelines/promo.json)
(clips with transitions, a photo with Ken Burns motion, titles, a logo, music and a colour grade).

An animated title: see [`examples/scenes/title_reveal.json`](examples/scenes/title_reveal.json).

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests generate their own sample photos, clips, music and subtitles, then run every tool against them,
including a real MCP session over stdio. All 105 pass on Linux with FFmpeg 6.1.

## Limits

- No AI image or video generation, voice-over or speech-to-text. This toolkit edits media; it doesn't invent it.
- AI background removal needs the optional `[ai]` install; the built-in fallback works best on plain backgrounds.
- Reversing a video loads it into memory, so it is limited to clips under 2 minutes.
- Big renders take as long as FFmpeg takes; calls wait until the file is written.

## License

MIT
