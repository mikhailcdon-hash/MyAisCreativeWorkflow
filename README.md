# AI Media Toolkit

A photo, video, audio and motion-graphics editor with **no user interface**, built to be driven by an AI.
You add it to Claude (or any MCP client) as an MCP server, then just ask:

> "Crop these product shots to 4:5, warm them up and put the logo bottom-right."
> "Cut the first 3 seconds of interview.mp4, add the music under it at 30% and burn in these captions."
> "Make a 5-second animated title card that says SPRING DROP."
> "Take the pauses out of my talking-head video, add pop-up captions and make a vertical version."

Think of it as Photoshop, Premiere, After Effects and Audition rolled into 85 tools, with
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
| Workspace | `workspace_info`, `project_open`, `media_list`, `media_import`, `media_probe`, `media_preview`, `history`, `list_operations`, `doctor`, `ai_models` (see, download or remove the trained AI models) |
| Photos | `image_edit`, `image_batch`, `image_create`, `image_composite`, `image_grid`, `image_remove_background`, `image_convert`, `image_analyze`, `image_compare`, `image_palette`, `image_export_sizes` (every social size in one go), `image_mask_preview` |
| Video | `video_edit`, `video_trim`, `video_cut`, `video_concat` (with transitions), `video_speed`, `video_speed_ramp`, `video_reverse`, `video_loop` (incl. boomerang), `video_freeze_frame`, `video_add_audio` (replace, mix or duck), `video_extract_audio`, `video_extract_frames`, `video_thumbnails`, `video_from_images` (Ken Burns slideshows), `video_subtitles`, `video_export` (mp4, webm, mov, mkv, gif, and render presets for H.265, AV1, ProRes 422/HQ/4444, DNxHR, lossless FFV1, and HDR10 or HLG HDR that keeps the full range of iPhone and other HDR footage; H.264, H.265 and AV1 are encoded on the graphics card when one works: Apple VideoToolbox, NVIDIA NVENC, Intel Quick Sync or AMD AMF), `video_export_social` (one video to YouTube, Shorts/TikTok/Reels, 4:5 feed and square versions in one go, at platform loudness), `video_detect_scenes`, `video_split`, `video_stack`, `video_green_screen`, `video_multicam` (sync 2-9 camera angles by their sound and cut between them by hand, automatically to whoever is talking, or on a rotation), `video_cutout` (rotoscoping without a green screen: cuts a subject out of every frame, optionally tracking a box around it, onto transparency, a colour, a blurred background or another picture or video, and can save the matte), `video_batch`, `timeline_render` |
| Smart editing | `video_track` (follow an object through a shot, like After Effects' tracker, and get keyframes to pin text, blurs or overlays to it), `video_camera_track` (3D camera tracking, like After Effects' 3D Camera Tracker: works out how the real camera moved, its lens and a 3D point cloud with the ground, and writes a Blender script that builds the animated camera over the footage, so 3D objects and text sit in the shot), `video_analyze` (understand a long video without watching it: interest over time, shot changes, peak moments, quiet stretches), `video_highlights` (a highlight reel or trailer from the best moments, cut on quiet points), `video_auto_reframe` (landscape to vertical with a crop that follows the people and action, jumping only at scene cuts), `video_jump_cut` (removes pauses), `video_montage` (cuts clips to the music's beat), `video_audiogram` (podcast clips with a live visualiser), `video_auto_captions`, `audio_transcribe`, `edit_by_transcript` (cut filler words, stutters or any phrase by editing the words, like Descript) |
| Colour | `video_hdr_grade` (grades HDR footage in full HDR, like Resolve's HDR palette: 32-bit linear light so highlights keep their range, exposure, white balance, contrast, saturation, ASC CDL, lift/gamma/gain, shadows and highlights, with windows, keyframes and mix, out to HDR10, HLG or a tone-mapped SDR version), `video_grade` (a colour page like DaVinci Resolve's: a stack of nodes, each with any photo edits, power windows, colour or brightness keys, a window that follows a tracked object, and keyframes on any number), `media_scopes` (waveform, RGB parade, vectorscope with the skin-tone line and histogram, plus plain readings of clipping, colour cast and skin tones), `color_match` (make one shot, photo or video, match another's colours), `lut_create` (turn any photo colour edit into a .cube LUT for Premiere, Resolve, Final Cut or phones), `lut_from_example` (learn a LUT from an original and a graded copy), and the `color_space` op in `image_edit`, `video_edit` and `video_grade` (turns flat camera log footage into normal video, like Resolve's Color Space Transform: Sony S-Log3, ARRI LogC3/LogC4, Panasonic V-Log, Canon Log 2/3, Apple Log, DJI D-Log, Fujifilm F-Log, Nikon N-Log and HLG, with a filmic highlight roll-off; `lut_create` can export it as a .cube), and the `aces_transform` op (an ACES colour pipeline like Resolve's ACES mode: Rec.709, sRGB, camera log or ACEScct/ACEScc in, the ACES output transform out, with the right AP0/AP1 gamuts and white point; `color_space` also takes `acescct`/`acescc` and an `aces` tone map) |
| Audio | `audio_edit`, `audio_batch`, `audio_mix` (a multitrack mixer like Audition's: per-track effects, pan, volume automation, mute/solo, music that ducks under a voice, a master bus and a loudness target), `audio_noise_reduction` (noise-print cleanup of hiss, hum and room tone, on audio or a video's sound), `audio_concat`, `audio_cut`, `audio_loop`, `audio_fit_length` (remix a song to an exact length on the beat, keeping its real ending), `audio_split_silence`, `audio_generate`, `audio_speak` (text to speech), `audio_voices`, `audio_analyze` (LUFS, peaks, silence), `audio_beats`, `audio_waveform`, `audio_spectrogram`, `audio_spectral_edit` (spectral editing like Audition's or iZotope RX: remove, turn down, keep only or repair a box of time and pitch, such as a phone ring, a cough or a whistle, and find steady tones like hum for you) |
| Motion graphics and compositing | `motion_render` (keyframed scenes that double as a multi-track compositor, like After Effects or a Premiere sequence: video, image, text and shape layers with in-points, blend modes, per-layer effects with keyframes, layer masks and track mattes, and each clip's own sound mixed in), `motion_preview`, `motion_template`, `node_composite` (node-based compositing like Resolve's Fusion page or Nuke: media, solid, effect, transform, merge, matte, mask and soft-edge nodes wired by name, so one key or matte can feed several branches, with keyframes and expressions on any number) |

**Photo operations (53):** crop, resize, rotate, flip, pad, round_corners, trim, smart_crop, fit_blur, perspective
(keystone fixes), lens (distortion and chromatic aberration), mirror; adjust, levels, curves, auto_enhance,
color_balance, white_balance, hsl (per-colour hue/saturation/lightness), split_tone, gradient_map, channel_mixer,
replace_color, color_match (copy the look of another photo), dehaze, filter (looks), lut (.cube files);
**masks and selective edits** (`selective` applies any edits only inside a rectangle, ellipse, gradient, brightness,
colour or image mask, feathered, or an automatic **subject** or **sky** selection like Lightroom's Select
Subject and Select Sky, with edges snapped to hair and branches; the subject comes from a trained AI model, see
[AI models](#ai-models); the same masks work as windows in `video_grade`); blur (gaussian, box, motion, tilt-shift), sharpen, denoise, heal (remove
spots and small objects), content_aware_fill (remove bigger objects and rebuild the area from real texture
around it, like Photoshop's Content-Aware Fill; give it an AI inpainting model, see below, and it invents what was
behind the object instead), redact (blur, pixelate or black-box faces/plates), vignette, grain, bloom, pixelate,
halftone, threshold, glitch, stylize; text (auto-fits the frame), shape, gradient, overlay (blend modes),
watermark (single or tiled), border, drop_shadow, outline, chroma_key, opacity, remove_background, mask_to_alpha.

**Video operations (43):** crop, resize, reframe (16:9 to 9:16 and back, with blur, crop or pad), rotate, flip,
mirror, letterbox, zoom (slow push-in), shake, stabilize (two-pass when available); adjust, color_balance,
white_balance, hsl, split_tone, curves, lut, color_ops (any photo colour edit, applied to video), filter,
posterize; blur, sharpen, denoise, vignette, grain, pixelate,
glow, chromatic_aberration, glitch, vhs, motion_blur, trails, edges, redact (blur moving regions); fade, fps (with smooth in-between frames for 24 to 60),
text, overlay (logos, picture-in-picture), timecode, progress_bar; volume, mute, normalize_audio. Transitions
include fade, dissolve, wipes, slides, circleopen and the rest of FFmpeg's xfade set.

**Audio operations (33):** volume, normalize, leveler, compress, limiter, gate, fade, tempo, pitch, speed (tape
style), eq, denoise, repair (declick, declip, dehum), deesser, voice_enhance (one-call podcast polish), echo,
reverb (room, hall, cathedral, plate), chorus, flanger, phaser, tremolo, vibrato, distortion, character voices
(robot, underwater, megaphone, walkie-talkie, cave, chipmunk, monster), lofi, stereo_widen, pan, autopan (8D),
remove_vocals (karaoke), trim_silence, reverse, channels, sample_rate.

**Motion graphics:** text, shapes, images, video, animated number counters, polygons and stars, progress rings,
arrows and paths that draw themselves on, and particles (confetti, snow, sparkles, bubbles, embers, rain,
hearts). Keyframes on position, scale, rotation, opacity, colour, blur, text reveal and progress; drop shadow
and glow on any layer; After Effects-style expressions on any animated value (`wiggle`, `loop_out`, `linear`/`ease`, `value_at`, `time`, maths, vectors); 14 easing curves; 13 in/out presets (fade, slides, pop, zoom, blur, typewriter, spin,
drop, wipe); transparent output (.mov ProRes 4444 or .webm) for overlays. 17 templates: `title_card`,
`lower_third`, `kinetic_text`, `typewriter`, `countdown`, `logo_reveal`, `quote`, `end_card`, `stat_counter`,
`subscribe`, `progress`, `callout`, `glitch_title`, `celebration`, `news_ticker`, `word_captions`, `shape_burst`,
in five styles (`dark`, `light`, `neon`, `cinematic`, `sakura`).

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
git clone https://github.com/mikhailcdon-hash/MyAisCreativeWorkflow.git
cd MyAisCreativeWorkflow
pipx install .            # or: uv tool install .   or: pip install .
```

Check everything is found:

```bash
ai-media-toolkit --check
```

### AI models

Subject selection, background removal and video cutouts use a trained neural network, like Photoshop's
Select Subject. The model files are big, so they are not in this repo: the first time one is needed it is
downloaded from its official release (the rembg project's ONNX builds on GitHub), checked against a SHA-256
checksum and kept in `~/.cache/ai-media-toolkit/models`, so it only happens once and then works offline.

| Model | Size | Licence | Use |
|---|---|---|---|
| `standard` (default): IS-Net general use ([DIS](https://github.com/xuebinqin/DIS)) | 179 MB | Apache-2.0 | Good all-rounder, about 1 s a photo on a laptop CPU |
| `fast`: U²-Net small ([U-2-Net](https://github.com/xuebinqin/U-2-Net)) | 4.6 MB | Apache-2.0 | Quick, softer edges; handy for long videos |
| `best`: BiRefNet Swin-tiny ([BiRefNet](https://github.com/ZhengPeng7/BiRefNet)) | 224 MB | MIT | Sharpest hair and fine edges; about 10 s a photo and ~7 GB of memory on CPU |

Ask Claude to run `ai_models` with `action: "download"` to fetch one ahead of time. Pick one per edit with
`model` (`"model": "best"` in a subject mask, or `image_remove_background(method="ai", model="best")`), or set
`AI_MEDIA_SUBJECT_MODEL` to a model name or to the path of your own salient-object `.onnx` file. Set
`AI_MEDIA_NO_DOWNLOAD=1` to never download; without a model, masks fall back to a built-in colour and edge
method. `AI_MEDIA_MODEL_DIR` moves the cache. On a Mac with Apple silicon or a PC with an NVIDIA card, the
models run on the graphics chip when your onnxruntime build supports it (`doctor` shows which).

**AI fill.** `content_aware_fill` copies real texture from around the hole. For bigger objects, where something
new has to be invented (the rest of a face, a doorway behind a person), point it at an AI inpainting model with
`"model": "path/to/model.onnx"` or the `AI_MEDIA_INPAINT_MODEL` setting. It takes LaMa or MI-GAN models in
ONNX form (image and mask in, picture out), such as the Apache-2.0 LaMa. These aren't downloaded
automatically, because there is no official ONNX release to check them against; bring your own file.

### Graphics card encoding

`video_export` uses the graphics card for H.264, H.265 and AV1 when one works (`hardware: "auto"`, the
default), which is many times faster than the CPU. `hardware: "off"` uses the CPU, which gives slightly
smaller files at the same quality. Set `AI_MEDIA_HARDWARE=auto` to use the graphics card for the toolkit's
in-between renders too.

Optional speech-to-text for transcripts and automatic captions (the first run downloads the speech model):

```bash
pipx install ".[transcribe]"         # or both: pipx install ".[ai,transcribe]"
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

## Recipes

The server also ships five ready-made recipes (MCP prompts). In Claude Code they show up as slash commands:

| Recipe | What it does |
|---|---|
| `/mcp__ai-media-toolkit__talking_head_cleanup` | cuts the pauses and filler words, polishes the voice, makes a vertical version that follows the speaker and adds pop-up captions |
| `/mcp__ai-media-toolkit__social_pack` | turns one photo into correctly sized posts for each platform |
| `/mcp__ai-media-toolkit__podcast_clip` | makes a vertical audiogram clip from a recording |
| `/mcp__ai-media-toolkit__beat_montage` | cuts a folder of clips to the beat of a song |
| `/mcp__ai-media-toolkit__product_photos` | gives a batch of product shots one clean, consistent look |

## Where files go

```
~/AIMediaWorkspace/                  (change with AI_MEDIA_WORKSPACE or --workspace)
  projects/
    default/
      inputs/        files copied in with media_import (a file, a folder, a pattern like *.mp4, or a list)
      outputs/       every result
      tmp/           scratch, cleaned after each call
      cache/         normal-range copies of HDR videos (safe to delete)
      history.jsonl  log of every edit
```

Inputs can be any path on the computer; they are read, never changed. Outputs must stay inside the
workspace unless you set `AI_MEDIA_ALLOW_ANY_OUTPUT=1`. If FFmpeg lives somewhere unusual, set
`AI_MEDIA_FFMPEG` and `AI_MEDIA_FFPROBE`.

iPhone media works as-is: portrait videos stored sideways with a rotate flag are treated upright, and HEIC
photos open through macOS's built-in converter (or `pip install pillow-heif` on other systems). Edited HEIC
photos are saved as JPG. HDR video (iPhone HLG, HDR10) is converted once to a normal-range copy in the
project's `cache/` folder and edited from there, so results don't come out grey; set `AI_MEDIA_KEEP_HDR=1` to
skip that.

Camera RAW photos (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2 and more) are developed with the camera's white
balance, through macOS's built-in converter on a Mac, or `pip install rawpy` elsewhere (FFmpeg can also open
DNG). The developed copy is cached, every photo edit works on it, and edits are saved as JPG unless you ask
for TIFF or PNG. The RAW file itself is never changed.

Long jobs (a 10-minute reframe, a big export) send a short "still working" progress note every 5 seconds
to clients that ask for progress, so they aren't mistaken for a hang. Each call runs on its own worker
thread with its own temp folder, so several calls can run at once.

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
including a real MCP session over stdio. All 363 pass on Linux with FFmpeg 6.1 (the real AI-model tests run when `AI_MEDIA_TEST_MODEL_DIR` points at downloaded models; they never download). Transcription and system
voices are tested with stand-ins, because the test machine has neither a speech model nor a voice installed.

## Limits

- No text-to-image or text-to-video generation. This toolkit edits media; it doesn't invent it from a prompt.
  AI fill needs an inpainting model that you supply (see AI models).
- 3D camera tracking runs on the CPU: a 5-second clip takes about half a minute to a minute. It needs a shot
  with detail and some camera movement; very blurry or plain shots, or ones full of moving people, solve badly
  (`solve_error_px` above about 1 says so). Lens distortion isn't modelled, so very wide lenses solve less well.
- Speech-to-text needs the optional `[transcribe]` install (`pipx install ".[transcribe]"`), and the first
  transcription downloads the speech model once. Text-to-speech uses the computer's own voices, which sound
  fine for drafts and scratch narration but aren't studio quality.
- Pop-up captions and motion graphics are drawn frame by frame, so a long video takes a few minutes.
- The AI subject models download once (5 to 224 MB). Offline, or with `AI_MEDIA_NO_DOWNLOAD=1`, masks fall back
  to a colour and contrast method that is hit and miss on busy scenes. The sky mask is always the built-in one.
- AI cutouts on video run the model on every frame: with `standard` that is about a second a frame on a CPU,
  so use `"model": "fast"` for long clips.
- Reversing a video loads it into memory, so it is limited to clips under 2 minutes.
- Big renders take as long as FFmpeg takes; calls wait until the file is written.
- Node composites, spectral edits and heavy effects run on the CPU with no graphics card speed-up, so a long
  HD node comp takes minutes rather than playing in real time as it would in Resolve.
- The ACES output transform is the widely used fitted curve, not the Academy's full reference transform, so
  it is close to Resolve's ACES look but not bit-identical.
- The audio mixer is a mixing engine, not a full console like Resolve's Fairlight: no buses beyond the master,
  no surround or immersive mixing and no plug-in hosting (VST/AU).
- There is no screen of its own: everything is driven by an AI through MCP, so there are no scrubbable
  timelines, live scopes or hands-on brushes.

## License

MIT
