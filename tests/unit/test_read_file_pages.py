"""Pages are measured in the JSON form stored in model history."""

import json

import pytest

from agent.security import PathSecurityError, restricted_files
from agent.tool_progress import WARNING
from agent.tools.base import ToolContext, ToolError
from agent.tools.builtin import MAX_TEXT_BYTES, READ_FILE_PAGE_BYTES, ReadFileTool
from agent.tools.patch_tools import EditByLinesTool


async def read(path, **options):
    page = await ReadFileTool().execute(
        ToolContext("test", path.parent), {"path": path.name, **options}
    )
    message = {"success": True, "output": page, "runtime_notice": WARNING}
    assert len(json.dumps(message, ensure_ascii=False).encode()) <= READ_FILE_PAGE_BYTES == 30_000
    return page


@pytest.mark.parametrize(
    "source,start,end,total,content",
    [
        ("", 1, 0, 0, ""),
        ("\n", 1, 1, 1, ""),
        ("a\r\n\r\nб\r\n", 2, 3, 3, "\nб"),
        ("x\n", 3, 2, 1, ""),
        ("short", 1, 1, 1, "short"),
    ],
)
async def test_short_read_keeps_existing_shape(tmp_path, source, start, end, total, content):
    path = tmp_path / "short"
    path.write_bytes(source.encode())
    assert await read(path, start_line=start) == {
        "path": path.name,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
        "content": content,
    }


async def test_whole_lines_and_exact_edit(tmp_path):
    path = tmp_path / "view.blade.php"
    rows = [f"{i} " + "я" * 100 for i in range(510)]
    path.write_text("\n".join(rows))
    page = await read(path)
    assert 1 < page["end_line"] < 500
    assert page["content"] == "\n".join(rows[: page["end_line"]])
    number = page["end_line"] + 1
    assert page["next"] == {"start_line": number, "start_char": 0}
    one = await read(path, max_lines=1, **page["next"])
    assert one["start_line"] == one["end_line"] == number
    assert one["next"] == {"start_line": number + 1, "start_char": 0}
    await EditByLinesTool().execute(
        ToolContext("test", tmp_path),
        {
            "path": path.name,
            "start_line": one["start_line"],
            "end_line": one["end_line"],
            "expected_old_text": one["content"] + "\n",
            "new_text": "new\n",
        },
    )
    rows[number - 1] = "new"
    assert path.read_text() == "\n".join(rows)


async def test_exact_byte_and_line_boundaries(tmp_path):
    path = tmp_path / "界"
    path.write_text("x" * READ_FILE_PAGE_BYTES)
    prefix = (await read(path))["content"]
    path.write_text(prefix)
    assert "partial_line" not in await read(path)
    path.write_text(prefix + "\n\nend")
    page = await read(path)
    assert page["content"] == prefix
    assert (await read(path, **page["next"]))["content"] == "\nend"
    path.write_text(prefix + "🙂")
    page = await read(path)
    assert page["content"] == prefix
    assert (await read(path, **page["next"]))["content"] == "🙂"
    path.write_text("x\n" * 2001)
    assert (await read(path))["next"]["start_line"] == 501
    assert (await read(path, max_lines=2000))["next"]["start_line"] == 2001


@pytest.mark.parametrize("unit", ["😃яe\u0301界", '"\\\t\x00', "abc"])
async def test_fragment_cursor_is_lossless_and_repeatable(tmp_path, unit):
    path = tmp_path / "fragment"
    original = unit * 12_000
    path.write_text("before\n" + original + "\nafter")
    first = await read(path)
    assert first["content"] == "before"
    cursor = first["next"]
    rebuilt = ""
    for _ in range(20):
        page = await read(path, **cursor)
        assert page == await read(path, **cursor)
        assert page["partial_line"] and page["start_char"] == len(rebuilt)
        assert page["start_line"] == page["end_line"] == 2
        assert page["content"]
        rebuilt += page["content"]
        cursor = page["next"]
        if cursor["start_line"] == 3:
            break
    assert rebuilt == original
    assert cursor == {"start_line": 3, "start_char": 0}
    assert (await read(path, **cursor))["content"] == "after"


async def test_mask_whole_source_before_offset_and_keep_guards(tmp_path):
    path = tmp_path / "text"
    prefix = "界" * 10_000
    path.write_text(prefix + ' password="' + "hidden" * 9000 + '" public')
    token = restricted_files.set(True)
    try:
        first = await read(path)
        tail = await read(path, **first["next"])
        assert first["content"] + tail["content"] == prefix + ' password="[REDACTED]" public'
        assert "next" not in tail
        path.write_text("short")
        with pytest.raises(ToolError, match="start_char"):
            await read(path, **first["next"])
        (tmp_path / "alias").symlink_to(path)
        with pytest.raises(PathSecurityError):
            await read(tmp_path / "alias", start_char=1)
    finally:
        restricted_files.reset(token)
    path.write_bytes(b"\xff")
    with pytest.raises(ToolError, match="UTF-8"):
        await read(path)
    path.write_bytes(b"x" * (MAX_TEXT_BYTES + 1))
    with pytest.raises(ToolError, match="larger"):
        await read(path)
