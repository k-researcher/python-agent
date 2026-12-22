"""Bounded edits by the designated writer. Consent is scoped to one room and source."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from agent.model_config import ResolvedModel
from agent.safe_fs import project_fs
from agent.security import restricted_files
from agent.team_materials import SOURCE, _allowed, masked
from agent.tools.base import ToolError, source_digest
from agent.tools.builtin import MAX_TEXT_BYTES

type Row = dict[str, Any]


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=520)
    old: str = Field(max_length=10000)
    new: str = Field(min_length=1, max_length=10000)


def instructions(scope: Row) -> str:
    modes = {
        f"@{i}/" if i else "./": scope["access"][i]
        for i, root in enumerate(scope.get("roots", []))
        if root
    }
    for i, item in enumerate(scope.get("copies", []), 1):
        modes[f"@copy{i}"] = item["access"]
    targets = [name for name, mode in modes.items() if mode in {"auto", "review"}]
    if not targets:
        return ""
    return (
        " Для запрошенных пользователем изменений в конце ответа добавь блок вида\n"
        '```team-edit\n[{"path":"src/example.py","old":"точный фрагмент","new":"замена"}]\n```\n'
        "Один уникальный фрагмент без номеров строк на файл. Для создания файла old пуст. "
        "Удалять нельзя. @copy1 — текстовая копия первого вложения. "
        "Изменения ещё не применены. Разрешённые цели: " + ", ".join(targets)
    )


def _resolve(scope: Row, name: str) -> tuple[Path | None, str, str]:
    if match := re.fullmatch(r"@copy([1-9][0-9]?)", name):
        n = int(match[1]) - 1
        item = scope["copies"][n]
        return None, str(n), item["access"]
    index = 0
    if name.startswith("@"):
        prefix, _, name = name.partition("/")
        if not re.fullmatch(r"@[1-9][0-9]?", prefix):
            raise ValueError
        index = int(prefix[1:])
    path = Path(name)
    if (
        path.is_absolute()
        or path.drive
        or not _allowed(path)
        or path.suffix.lower() not in SOURCE
        or ".." in path.parts
        or not scope["roots"][index]
    ):
        raise ValueError
    root = Path(scope["roots"][index])
    if root.resolve(strict=True) != root:
        raise ValueError
    # Do not let an alias override a more restrictive grant on an overlapping root.
    mode = scope["access"][index]
    for i, base in enumerate(scope["roots"]):
        if base and (root / path).is_relative_to(Path(base)):
            if scope["access"][i] == "read":
                raise ValueError
            if scope["access"][i] == "review":
                mode = "review"
    return root, path.as_posix(), mode


def _run(
    scope: Row, change: Change, models: list[ResolvedModel], expected: str | None = None
) -> Row:
    root, path, mode = _resolve(scope, change.path)
    if mode not in {"auto", "review"} or not change.new.strip():
        raise ValueError
    fs = project_fs(root) if root else None
    before: str | None
    if fs is None:
        before = scope["copies"][int(path)]["text"]
    elif change.old:
        before = fs.read_text(path, max_bytes=MAX_TEXT_BYTES, single_link=True)
    elif not fs.exists(path):
        before = None
    else:
        raise ValueError
    if before is not None:
        if not change.old or before.count(change.old) != 1:
            raise ValueError
        after = before.replace(change.old, change.new, 1)
    else:
        after = change.new
    if (
        before == after
        or len(after.encode()) > MAX_TEXT_BYTES
        or "\x00" in after
        or "[REDACTED]" in after
        or any(masked(s, models) != s for s in (before or "", after, change.path))
    ):
        raise ValueError
    version = source_digest(before).hex()
    result: Row = {
        "change": change.model_dump(),
        "access": mode,
        "version": version,
        "path": change.path,
    }
    if expected is None:
        diff = "\n".join(
            difflib.unified_diff(
                (before or "").splitlines(),
                after.splitlines(),
                lineterm="",
                fromfile=change.path,
                tofile=change.path,
            )
        )
        if len(diff) > 40000:
            raise ValueError
        result["diff"] = diff
    elif expected != version:
        raise ValueError
    elif fs is None:
        result["copy"] = after
    elif before is None:
        fs.create_text_exclusive(path, after)
    else:
        fs.replace_if_unchanged(path, before, after)
    return result


def prepare(scope: Row, text: str, models: list[ResolvedModel]) -> list[Row]:
    if not instructions(scope) or "```team-edit" not in text:
        return []
    token = restricted_files.set(True)
    try:
        block = re.search(r"(?:^|\n)```team-edit\s*\n(.+?)\n```[ \t]*(?:\n|$)", text, re.S)
        if not block or text.count("```team-edit") != 1:
            raise ValueError
        changes = TypeAdapter(list[Change]).validate_json(block[1])
        if not 1 <= len(changes) <= 10 or len({c.path for c in changes}) != len(changes):
            raise ValueError
        return [_run(scope, c, models) for c in changes]
    except (OSError, ValueError, KeyError, IndexError, ToolError, RuntimeError):
        return [{"error": "Правки не применены. Проверьте формат, доступ и исходный фрагмент."}]
    finally:
        restricted_files.reset(token)


def apply_change(scope: Row, patch: Row, models: list[ResolvedModel]) -> Row:
    token = restricted_files.set(True)
    try:
        change = Change.model_validate(patch["change"])
        result = _run(scope, change, models, patch["version"])
        return {"path": change.path, **({"copy": result["copy"]} if "copy" in result else {})}
    except (OSError, ValueError, KeyError, IndexError, ToolError, RuntimeError):
        return {"error": "Не применено. Исходник или доступ изменился."}
    finally:
        restricted_files.reset(token)
