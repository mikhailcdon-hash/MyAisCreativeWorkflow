import asyncio
import json
import os
import sys
from pathlib import Path

import pytest


def test_workspace_tools(call, ws, tmp_path):
    info = call("workspace_info")
    assert info["project"] == "default"
    ext = tmp_path / "outside.png"
    from PIL import Image
    Image.new("RGB", (10, 10), "red").save(ext)
    r = call("media_import", source=str(ext))
    assert Path(r["output"]).parent.name == "inputs"
    assert any(f["path"].endswith("outside.png") for f in call("media_list", subdir="inputs"))
    assert call("media_probe", path="inputs/clip1.mp4")["fps"] == 30
    assert call("history", limit=5)
    ops = call("list_operations", category="all")
    assert {"image_ops", "video_ops", "audio_ops", "motion"} <= set(ops)
    one = call("list_operations", category="image", op="adjust")
    assert one["image_ops"][0]["op"] == "adjust"
    d = call("doctor")
    assert d["ffmpeg"] and d["filters"]["xfade"]


def test_import_folders_patterns_and_lists(call, tmp_path):
    from PIL import Image
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    for n in ("a.jpg", "b.jpg", "c.png"):
        Image.new("RGB", (8, 8), "blue").save(shoot / n)
    (shoot / "notes.txt").write_text("not media")
    r = call("media_import", source=str(shoot))
    assert sorted(r["imported"]) == ["inputs/a.jpg", "inputs/b.jpg", "inputs/c.png"]
    r = call("media_import", source=str(shoot / "*.jpg"))
    assert sorted(r["imported"]) == ["inputs/a-1.jpg", "inputs/b-1.jpg"]
    r = call("media_import", source=str(shoot / "a.jpg"), sources=[str(shoot / "c.png")])
    assert sorted(r["imported"]) == ["inputs/a-2.jpg", "inputs/c-1.png"]
    with pytest.raises(Exception) as e:
        call("media_import", source=str(shoot), name="x.jpg")
    assert "single file" in str(e.value)
    with pytest.raises(Exception) as e:
        call("media_import", source=str(tmp_path / "missing"))
    assert "No file or folder" in str(e.value)
    with pytest.raises(Exception) as e:
        call("media_import", source=str(shoot / "*.mov"))
    assert "Nothing to import" in str(e.value)


def test_preview_returns_images(call):
    for p in ("inputs/photo.jpg", "inputs/clip1.mp4", "inputs/music.wav"):
        content = call("media_preview", path=p)
        item = content[0] if isinstance(content, (list, tuple)) else content
        assert getattr(item, "type", None) == "image" or "image" in str(type(item)).lower(), content


def test_output_outside_workspace_refused(call):
    with pytest.raises(Exception) as e:
        call("image_convert", input="inputs/photo.jpg", output="/tmp/escape.png")
    assert "outside the workspace" in str(e.value)


def test_projects_are_separate(call, ws):
    call("project_open", name="Second Project")
    assert call("workspace_info")["project"] == "Second-Project"
    call("project_open", name="default")


def test_real_stdio_session(tmp_path):
    """Start the server as a subprocess and talk to it over MCP stdio, exactly like Claude does."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    src = str(Path(__file__).resolve().parents[1] / "src")
    params = StdioServerParameters(command=sys.executable, args=["-m", "ai_media_toolkit", "--workspace", str(tmp_path)],
                                   env={**os.environ, "PYTHONPATH": src})

    async def go():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = await s.list_tools()
                names = {t.name for t in tools.tools}
                assert {"image_edit", "video_edit", "motion_render", "timeline_render"} <= names
                res = await s.call_tool("audio_generate", {"duration": 1})
                text = res.content[0].text
                assert json.loads(text)["ok"]
                bad = await s.call_tool("media_probe", {"path": "missing.mov"})
                is_err = getattr(bad, "is_error", None)
                if is_err is None:
                    is_err = getattr(bad, "isError", None)
                assert is_err and "not found" in bad.content[0].text
                return len(names)

    assert asyncio.run(go()) >= 40


def test_unknown_ops_suggest_the_right_one(call):
    import pytest

    with pytest.raises(Exception, match="Use adjust"):
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "brightnes"}])
    with pytest.raises(Exception, match="video operation"):
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "vhs"}])
    with pytest.raises(Exception, match="Did you mean 'reverb'"):
        call("audio_edit", input="inputs/voice.wav", operations=[{"op": "reverbb"}])


def test_recipe_prompts(server):
    import asyncio

    prompts = asyncio.run(server.list_prompts())
    names = {p.name for p in prompts}
    assert {"talking_head_cleanup", "social_pack", "podcast_clip", "beat_montage", "product_photos"} <= names
    r = asyncio.run(server.get_prompt("podcast_clip", {"audio": "inputs/voice.wav", "title": "Ep 1"}))
    text = r.messages[0].content.text
    assert "video_audiogram" in text and "Ep 1" in text


def test_bad_settings_explain_themselves(call):
    import pytest

    with pytest.raises(Exception, match=r"saturation goes from -1 to 1 \(for example 0.2 means \+20%\), got 30"):
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "adjust", "saturation": 30}])
    with pytest.raises(Exception, match="colour is not a setting of this operation"):
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "text", "text": "hi", "colour": "red"}])
    with pytest.raises(Exception, match="contrast goes from -1 to 1"):
        call("video_edit", input="inputs/clip1.mp4", operations=[{"op": "adjust", "contrast": 25}])
    with pytest.raises(Exception, match="Bad settings for audio op"):
        call("audio_edit", input="inputs/voice.wav", operations=[{"op": "volume", "loud": 3}])


def test_output_folders_stay_in_the_workspace(call):
    import pytest

    escape = "/" + "../" * 12 + "tmp/escape_folder_test"
    with pytest.raises(Exception, match="outside the workspace"):
        call("video_extract_frames", input="inputs/clip1.mp4", count=1, output_folder=escape)
    with pytest.raises(Exception, match="outside the workspace"):
        call("image_batch", inputs=["inputs/photo.jpg"], operations=[{"op": "flip"}], output_folder=escape)
    import os

    assert not os.path.exists("/tmp/escape_folder_test")


def test_parallel_calls_keep_their_own_temp_files(call, ws):
    from concurrent.futures import ThreadPoolExecutor

    # audiograms and LUT colour matching both lean on temp files; run several at once
    jobs = [("video_audiogram", {"audio": "inputs/voice.wav", "style": "wave", "width": 320, "height": 320}),
            ("color_match", {"input": "inputs/clip1.mp4", "reference": "inputs/photo.jpg"}),
            ("video_audiogram", {"audio": "inputs/voice.wav", "style": "bars", "width": 320, "height": 320}),
            ("color_match", {"input": "inputs/clip2.mp4", "reference": "inputs/photo.jpg"})]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda j: call(j[0], **j[1]), jobs))
    assert all(r["ok"] for r in results)
    tmp = ws.project_dir / "tmp"
    assert not tmp.exists() or not any(tmp.iterdir())  # every call cleaned up after itself


def test_helpful_errors_for_wrong_name_and_wrong_kind(call):
    call("image_convert", input="inputs/photo.jpg", output="photo_final.png")
    with pytest.raises(Exception) as e:
        call("media_probe", path="outputs/photo-final.png")
    assert "Did you mean 'outputs/photo_final.png'" in str(e.value)
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/clip1.mp4", operations=[{"op": "filter", "name": "grayscale"}])
    assert "is a video, not an image" in str(e.value)


def test_long_calls_send_progress_and_schemas_stay_clean(tmp_path):
    """A client that asks for progress hears from long calls; the hidden context parameter never shows in schemas."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    src = str(Path(__file__).resolve().parents[1] / "src")
    params = StdioServerParameters(command=sys.executable, args=["-m", "ai_media_toolkit", "--workspace", str(tmp_path)],
                                   env={**os.environ, "PYTHONPATH": src, "AI_MEDIA_HEARTBEAT_SECONDS": "0.2"})
    notes = []

    async def on_progress(progress, total, message):
        notes.append(message)

    async def go():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = (await s.list_tools()).tools
                for t in tools:
                    schema = json.dumps(t.input_schema if hasattr(t, "input_schema") else t.inputSchema)
                    assert "mcp_context" not in schema, t.name
                    assert t.description and len(t.description) > 20, t.name
                res = await s.call_tool("motion_template", {"name": "title_card", "params": {"title": "Hi", "duration": 2}},
                                        progress_callback=on_progress)
                assert json.loads(res.content[0].text)["ok"]

    asyncio.run(go())
    assert notes and "still working" in notes[0], notes


def test_wrong_setting_names_get_a_suggestion(call):
    with pytest.raises(Exception) as e:
        call("video_edit", input="inputs/clip1.mp4", operations=[{"op": "overlay", "path": "inputs/photo.jpg", "scale": 0.3}])
    assert "did you mean width_percent" in str(e.value)
    with pytest.raises(Exception) as e:
        call("image_edit", input="inputs/photo.jpg", operations=[{"op": "adjust", "saturaton": 0.2}])
    assert "did you mean saturation" in str(e.value)
