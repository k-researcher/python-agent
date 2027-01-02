"""Bound read_many including escaped JSON, errors and cursors."""

import json

import pytest

from agent.security import restricted_files
from agent.tool_progress import WARNING
from agent.tools.base import ToolContext
from agent.tools.builtin import ReadFileTool, ReadManyTool


async def read(root, paths, **options):
    args = {"paths": paths, **options}
    page = await ReadManyTool().execute(ToolContext("test", root), args)
    envelope = {"success": True, "output": page, "runtime_notice": WARNING}
    assert len(json.dumps(envelope, ensure_ascii=False).encode()) <= 30_000
    assert 0 < len(page["files"]) <= len(paths)
    if len(page["files"]) < len(paths):
        assert page["next_index"] == len(page["files"])
    else:
        assert "next_index" not in page
    assert set(page.get("read_file", {})) == {
        str(i) for i, row in enumerate(page["files"]) if row.get("truncated")
    }
    return page


async def test_short_response_and_repeated_paths(tmp_path):
    (tmp_path / "short").write_bytes("я\r\n".encode())
    (tmp_path / "empty").touch()
    row = {"path": "short", "content": "я\r\n", "truncated": False}
    empty = {"path": "empty", "content": "", "truncated": False}
    assert await read(tmp_path, ["short", "empty", "short"]) == {"files": [row, empty, row]}


async def test_combined_escaped_previews_stop_before_list_end(tmp_path):
    (tmp_path / "same").write_text('"\t' * 1500)
    paths = ["same"] * 20
    page = await read(tmp_path, paths, max_bytes_per_file=1000)
    assert 1 < page["next_index"] < 20
    for i, row in enumerate(page["files"]):
        assert 0 < len(row["content"]) <= 1000
        assert page["read_file"][str(i)] == {
            "start_line": 1,
            "start_char": len(row["content"]),
        }


@pytest.mark.parametrize("options", [{}, {"max_bytes_per_file": 200_000}])
async def test_twenty_large_files_in_order_with_escaped_text(tmp_path, options):
    paths = [f"файл-{i}" for i in range(20)]
    for i, name in enumerate(paths):
        (tmp_path / name).write_text(f"{i} " + '界🙂"\\\t\x00' * 20_000)
    seen = []
    while paths:
        page = await read(tmp_path, paths, **options)
        assert page == await read(tmp_path, paths, **options)
        for i, row in enumerate(page["files"]):
            assert row["path"] == paths[i] and row["truncated"] and row["content"]
            assert (tmp_path / paths[i]).read_text().startswith(row["content"])
            assert page["read_file"][str(i)] == {"start_line": 1, "start_char": len(row["content"])}
            seen.append(row["path"])
        paths = paths[page.get("next_index", len(paths)) :]
    assert seen == [f"файл-{i}" for i in range(20)]


@pytest.mark.parametrize(
    "limit,line,char,tail",
    [
        (1, 1, 0, "я\nabc🙂\nend"),
        (2, 2, 0, "abc🙂\nend"),
        (3, 2, 0, "abc🙂\nend"),
        (4, 2, 0, "abc🙂\nend"),
        (7, 2, 3, "🙂"),
        (11, 3, 0, "end"),
        (12, 3, 0, "end"),
    ],
)
async def test_read_file_cursor_across_crlf_and_unicode(tmp_path, limit, line, char, tail):
    (tmp_path / "text").write_bytes("я\r\nabc🙂\nend".encode())
    page = await read(tmp_path, ["text"], max_bytes_per_file=limit)
    assert len(page["files"][0]["content"].encode()) <= limit
    cursor = page["read_file"]["0"]
    assert cursor == {"start_line": line, "start_char": char}
    result = await ReadFileTool().execute(ToolContext("test", tmp_path), {"path": "text", **cursor})
    assert result["content"] == tail


async def test_oversized_error_always_advances_and_keeps_following_file(tmp_path):
    (tmp_path / "ok").write_text("visible")
    paths = ["missing", "\t" * 40_000, "ok"]
    first = await read(tmp_path, paths)
    assert first["next_index"] == 1 and "error" in first["files"][0]
    second = await read(tmp_path, paths[first["next_index"] :])
    assert second["next_index"] == 1 and "error" in second["files"][0]
    assert second["files"][0]["path"] == "[omitted]"
    last = await read(tmp_path, paths[2:])
    assert last["files"][0]["content"] == "visible"


async def test_oversized_diagnostic_does_not_repeat_failed_path(tmp_path, monkeypatch):
    from agent.safe_fs import project_fs
    from agent.tools.base import ToolError

    fs = project_fs(tmp_path)

    def fail(*args, **kwargs):
        raise ToolError("\x00" * 6000)

    monkeypatch.setattr(fs, "read_text", fail)
    monkeypatch.setattr("agent.tools.builtin._safe_fs", lambda root: fs)
    page = await read(tmp_path, ["one", "two"])
    assert "error" in page["files"][0] and page["next_index"] == 1


async def test_errors_and_links_do_not_leak_or_gain_continuations(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("private_marker")
    (root / "symlink").symlink_to(outside)
    (root / "hardlink").hardlink_to(outside)
    (root / "data").mkdir()
    (root / "data" / "file").write_text("private_marker")
    (root / "ok").write_text("public")
    paths = ["../outside", "symlink", "hardlink", "data/file", "password=private_marker", "ok"]
    token = restricted_files.set(True)
    try:
        result = await read(root, paths)
    finally:
        restricted_files.reset(token)
    assert "private_marker" not in str(result)
    assert "read_file" not in result and len(result["files"]) == len(paths)
    assert all("error" in row for row in result["files"][:-1])
    assert result["files"][-1]["content"] == "public"
