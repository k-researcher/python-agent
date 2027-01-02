from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex

from agent.redaction import redact_project_text
from agent.sandbox import SandboxUnavailableError
from agent.sandbox import prepare as prepare_sandbox
from agent.security import PathGuard, PathSecurityError, restricted_files, restricted_path

if TYPE_CHECKING:
    from agent.safe_fs import ProjectFS
from agent.tools.base import RiskLevel, Tool, ToolContext, ToolError
from agent.trusted_commands import trusted_local_command, trusted_program_path

MAX_TEXT_BYTES = 1_000_000
READ_FILE_PAGE_BYTES = 30_000
MAX_COMMAND_OUTPUT = 100_000
# Without a shell these tokens reach the program as plain arguments; reject them instead.
SHELL_OPERATOR_TOKENS = frozenset({"&&", "||", ";", "|", "&", ">", ">>", "<", "2>", "2>&1"})


def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    """Kill the command and everything it spawned (it runs in its own session)."""
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    elif process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()


def _safe_fs(root: Path) -> ProjectFS:
    # Imported lazily: agent.safe_fs imports agent.tools.base, which initialises this package.
    from agent.safe_fs import project_fs

    return project_fs(root)


def _read_text(path: Path) -> str:
    if path.stat().st_size > MAX_TEXT_BYTES:
        raise ToolError(f"File is larger than {MAX_TEXT_BYTES} bytes")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError("File is not valid UTF-8 text") from exc


def _truncate_utf8(content: str, max_bytes: int) -> str:
    """Cut decoded text so its UTF-8 length fits max_bytes at a character boundary."""
    if not content:
        return content
    encoded = content.encode("utf-8")
    if len(encoded) <= max_bytes:
        return content
    end = max_bytes
    while end > 0:
        try:
            return encoded[:end].decode("utf-8")
        except UnicodeDecodeError:
            end -= 1
    return ""


class ListDirTool(Tool):
    name = "list_dir"
    description = "List files and directories inside the selected project."
    risk_level = RiskLevel.read_only
    parallel_safe = True
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        path = PathGuard(context.project_root).resolve(str(arguments.get("path", ".")))
        if not path.is_dir():
            raise ToolError("Path is not a directory")
        entries = [
            {"name": item.name, "type": "directory" if item.is_dir() else "file"}
            for item in sorted(
                path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
            )
            if not restricted_files.get()
            or (
                not item.is_symlink()
                and not restricted_path(item.relative_to(context.project_root))
            )
        ]
        return {"path": str(path.relative_to(context.project_root)), "entries": entries[:1000]}


def _json_text_bytes(text: str) -> int:
    """Cost inside a JSON string in the tool message, excluding both quotes."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _line_fragment(line: str, budget: int) -> str:
    """Largest prefix that fits after JSON escaping, cut only between code points."""
    low, high = 0, min(len(line), budget)
    while low < high:
        mid = (low + high + 1) // 2
        if _json_text_bytes(line[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return line[:low]


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a bounded UTF-8 page. To continue, reuse path and max_lines with both "
        "fields from next. Join partial_line fragments of the same line without a "
        "newline. Never use a fragment as a complete line for editing."
    )
    risk_level = RiskLevel.read_only
    parallel_safe = True
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1, "default": 1},
            "start_char": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based Unicode offset in the masked line from next.",
            },
            "max_lines": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 500},
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        path = PathGuard(context.project_root).resolve(str(arguments["path"]))
        if not path.is_file():
            raise ToolError("Path is not a file")
        if restricted_files.get():
            content = _safe_fs(context.project_root).read_text(
                str(arguments["path"]), max_bytes=MAX_TEXT_BYTES
            )
        else:
            content = _read_text(path)
        lines = redact_project_text(content).splitlines()
        start = max(1, int(arguments.get("start_line", 1)))
        count = min(2000, max(1, int(arguments.get("max_lines", 500))))
        offset = int(arguments.get("start_char", 0))
        if offset and (offset < 0 or start > len(lines) or offset >= len(lines[start - 1])):
            raise ToolError("Invalid start_char for this line. Read the line again from 0.")

        relative = str(path.relative_to(context.project_root))
        # Reserve space for the result envelope, line numbers, cursor and runtime notice.
        remaining = READ_FILE_PAGE_BYTES - _json_text_bytes(relative) - 1024
        if remaining < 6:
            raise ToolError("Path too long for a read_file page")
        selected: list[str] = []
        next_char = 0
        # A fragment always travels alone, including the final tail of a long line.
        if offset:
            count = 1
        for line in lines[start - 1 : start - 1 + count]:
            line = line[offset:]
            if selected:
                remaining -= 2  # JSON escapes each joining newline as \n.
            size = len(line) if len(line) > remaining else _json_text_bytes(line)
            if size > remaining:
                if not selected:
                    fragment = _line_fragment(line, remaining)
                    selected.append(fragment)
                    next_char = offset + len(fragment)
                break
            selected.append(line)
            remaining -= size

        end = start + len(selected) - 1
        page: dict[str, Any] = {
            "path": relative,
            "start_line": start,
            "end_line": end,
            "total_lines": len(lines),
            "content": "\n".join(selected),
        }
        if offset or next_char:
            page.update(partial_line=True, start_char=offset)
        if next_char or end < len(lines):
            page["next"] = {"start_line": end if next_char else end + 1, "start_char": next_char}
        return page


class SearchFilesTool(Tool):
    name = "search_files"
    description = "Search UTF-8 project files using a regular expression."
    risk_level = RiskLevel.read_only
    parallel_safe = True
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "default": "."},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        root = PathGuard(context.project_root).resolve(str(arguments.get("path", ".")))
        return await asyncio.to_thread(
            self._search,
            context.project_root,
            root,
            str(arguments["pattern"]),
            min(200, int(arguments.get("max_results", 50))),
        )

    @staticmethod
    def _search(project_root: Path, root: Path, pattern_value: str, limit: int) -> dict[str, Any]:
        pattern = regex.compile(pattern_value)
        guard = PathGuard(project_root)
        matches: list[dict[str, Any]] = []
        candidates = [root] if root.is_file() else root.rglob("*")
        for path in candidates:
            excluded = any(part in {".git", ".venv", "node_modules"} for part in path.parts)
            if not path.is_file() or excluded:
                continue
            try:
                guard.resolve(str(path))
                if path.stat().st_size > MAX_TEXT_BYTES:
                    continue
                content = (
                    _safe_fs(project_root).read_text(str(path), max_bytes=MAX_TEXT_BYTES)
                    if restricted_files.get()
                    else path.read_text(encoding="utf-8")
                )
                for number, line in enumerate(redact_project_text(content).splitlines(), 1):
                    if pattern.search(line, timeout=0.05):
                        matches.append(
                            {
                                "path": str(path.relative_to(project_root)),
                                "line": number,
                                "text": line[:500],
                            }
                        )
                        if len(matches) >= limit:
                            return {"matches": matches, "truncated": True}
            except (OSError, UnicodeDecodeError, TimeoutError, ValueError, ToolError):
                continue
        return {"matches": matches, "truncated": False}


class GlobTool(Tool):
    name = "glob"
    description = "Find project files matching a glob pattern."
    risk_level = RiskLevel.read_only
    parallel_safe = True
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "default": "."},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 200},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        root = PathGuard(context.project_root).resolve(str(arguments.get("path", ".")))
        return await asyncio.to_thread(
            self._glob,
            context.project_root,
            root,
            str(arguments["pattern"]),
            min(1000, int(arguments.get("max_results", 200))),
        )

    @staticmethod
    def _glob(project_root: Path, root: Path, pattern_value: str, limit: int) -> dict[str, Any]:
        guard = PathGuard(project_root)
        excluded = frozenset({".git", ".venv", "node_modules", "__pycache__"})
        matches: list[str] = []
        for path in root.glob(pattern_value):
            if not path.is_file():
                continue
            try:
                relative = path.relative_to(project_root)
                guard.resolve(str(path))
            except (PathSecurityError, OSError, ValueError):
                continue
            if any(part in excluded for part in relative.parts):
                continue
            matches.append(str(relative))
        matches.sort()
        return {"paths": matches[:limit], "truncated": len(matches) > limit}


def _read_file_cursor(prefix: str, following: str) -> dict[str, int]:
    """Locate the first unseen text in read_file's splitlines() coordinates."""
    lines = prefix.splitlines(keepends=True)
    if not lines:
        return {"start_line": 1, "start_char": 0}
    # After a separator (including a split CRLF), or just before the separator
    # of a complete line, read_file must start at the next line, not past EOL.
    if lines[-1][-1].splitlines() == [""] or following.splitlines() == [""]:
        return {"start_line": len(lines) + 1, "start_char": 0}
    return {"start_line": len(lines), "start_char": len(lines[-1])}


class ReadManyTool(Tool):
    name = "read_many"
    description = (
        "Read a bounded UTF-8 preview in input order. If next_index is present, "
        "call read_many on paths[next_index:] with the same per-file limit. "
        "For truncated files, call read_file with paths[i] and the cursor in "
        "read_file[str(i)]. Indices start at zero in each request."
    )
    risk_level = RiskLevel.read_only
    parallel_safe = True
    input_schema = {
        "type": "object",
        "properties": {
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 20,
            },
            "max_bytes_per_file": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200000,
                "default": 50000,
            },
        },
        "required": ["paths"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        max_bytes = min(200000, max(1, int(arguments.get("max_bytes_per_file", 50000))))
        paths = [str(value) for value in arguments["paths"]]
        return await asyncio.to_thread(self._read_all, context.project_root, paths, max_bytes)

    @staticmethod
    def _read_all(project_root: Path, paths: list[str], max_bytes: int) -> dict[str, Any]:
        guard = PathGuard(project_root)
        fs = _safe_fs(project_root)
        files: list[dict[str, Any]] = []
        cursors: dict[str, dict[str, int]] = {}
        # Leave room for the outer JSON, next_index and an optional runtime notice.
        remaining = READ_FILE_PAGE_BYTES - 1024
        cursor_bytes = 64  # Two-digit index and two offsets bounded by MAX_TEXT_BYTES.
        for index, value in enumerate(paths):
            if remaining < 1024:
                break
            content = None
            try:
                # The file layer validates the raw path first: platform name forms and
                # link entries are refused before anything resolves the path. PathGuard
                # afterwards only normalizes the display name of a validated path.
                raw = fs.read_text(value, max_bytes=MAX_TEXT_BYTES, single_link=True)
                path = guard.resolve(value)
                row: dict[str, Any] = {
                    "path": redact_project_text(str(path.relative_to(project_root))),
                    "content": "",
                    "truncated": False,
                }
                content = redact_project_text(raw)
            except (ToolError, OSError, RuntimeError, ValueError) as exc:
                row = {"path": redact_project_text(value), "error": redact_project_text(str(exc))}

            # Count the escaped path/error, row separator and possible read_file cursor.
            try:
                overhead = len(json.dumps(row, ensure_ascii=False).encode("utf-8")) + 2
            except UnicodeEncodeError:
                files.append({"path": "[omitted]", "error": "Invalid UTF-8 path"})
                break
            room = remaining - overhead - cursor_bytes
            if room < 6:
                if files:
                    break
                # Never return an empty page pointing back at the same oversized entry.
                files.append({"path": "[omitted]", "error": "Path or error exceeds page size"})
                break
            remaining -= overhead
            if content is not None:
                preview = _truncate_utf8(content, min(max_bytes, room))
                size = _json_text_bytes(preview)
                if size > room:
                    preview = _line_fragment(preview, room)
                    size = _json_text_bytes(preview)
                row["content"] = preview
                remaining -= size
                if len(preview) < len(content):
                    row["truncated"] = True
                    cursors[str(index)] = _read_file_cursor(preview, content[len(preview)])
                    remaining -= cursor_bytes
            files.append(row)

        page: dict[str, Any] = {"files": files}
        if cursors:
            page["read_file"] = cursors
        if len(files) < len(paths):
            page["next_index"] = len(files)
        return page


def _reviewed_text(fs: ProjectFS, context: ToolContext, path: str) -> str:
    original = fs.read_text(path, max_bytes=MAX_TEXT_BYTES, single_link=True)
    context.verify_sources([original])
    return original


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create or overwrite an UTF-8 text file inside the selected project."
    risk_level = RiskLevel.local_write
    allowed_modes = frozenset({"dev"})
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        content = str(arguments["content"])
        fs = _safe_fs(context.project_root)
        if context.create_only:
            relative = fs.create_text_exclusive(str(arguments["path"]), content)
        elif context.reviewed_version:
            path = str(arguments["path"])
            relative = fs.replace_if_unchanged(path, _reviewed_text(fs, context, path), content)
        else:
            relative = fs.write_text(str(arguments["path"]), content)
        return {"path": str(relative), "bytes_written": len(content.encode("utf-8"))}


class EditFileTool(Tool):
    name = "edit_file"
    description = "Replace one exact text fragment in a project file."
    risk_level = RiskLevel.local_write
    allowed_modes = frozenset({"dev"})
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean", "default": False},
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        path = str(arguments["path"])
        if context.reviewed_version:
            relative, _, replacements = _apply_multi_edit(context, path, [arguments])
        else:
            relative, replacements = _safe_fs(context.project_root).edit_text(
                path,
                str(arguments["old_text"]),
                str(arguments["new_text"]),
                replace_all=bool(arguments.get("replace_all", False)),
            )
        return {"path": str(relative), "replacements": replacements}


def _apply_multi_edit(
    context: ToolContext, path_value: str, edits: list[dict[str, Any]]
) -> tuple[Path, int, int]:
    fs = _safe_fs(context.project_root)
    applied = [
        (str(edit["old_text"]), str(edit["new_text"]), bool(edit.get("replace_all", False)))
        for edit in edits
    ]
    if context.reviewed_version:
        from agent.safe_fs import apply_text_edits

        original = _reviewed_text(fs, context, path_value)
        updated, replacements = apply_text_edits(original, applied)
        relative = fs.replace_if_unchanged(path_value, original, updated)
    else:
        relative, replacements = fs.edit_many(path_value, applied)
    return relative, len(applied), replacements


class MultiEditTool(Tool):
    name = "multi_edit"
    description = "Apply a chain of text edits to one file atomically."
    risk_level = RiskLevel.local_write
    allowed_modes = frozenset({"dev"})
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "edits": {
                "type": "array",
                "minItems": 1,
                "maxItems": 50,
                "items": {
                    "type": "object",
                    "properties": {
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                        "replace_all": {"type": "boolean", "default": False},
                    },
                    "required": ["old_text", "new_text"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["path", "edits"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        relative, edits_applied, replacements = await asyncio.to_thread(
            _apply_multi_edit,
            context,
            str(arguments["path"]),
            arguments["edits"],
        )
        return {"path": str(relative), "edits_applied": edits_applied, "replacements": replacements}


class RemoveFileTool(Tool):
    name = "remove_file"
    description = "Delete one file inside the selected project."
    risk_level = RiskLevel.destructive
    allowed_modes = frozenset({"dev"})
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        path = str(arguments["path"])
        fs = _safe_fs(context.project_root)
        if context.reviewed_version:
            relative = fs.remove_if_unchanged(path, _reviewed_text(fs, context, path))
        else:
            relative = fs.remove_file(path)
        return {"removed": str(relative)}


class ShellTool(Tool):
    name = "shell"
    description = (
        "Run one program with its arguments in the project root, without a shell. "
        "Operators such as &&, ||, ;, |, > and < are not supported, and cd is not needed: "
        "make one call for each command and use paths relative to the project root."
    )
    risk_level = RiskLevel.process_execution
    allowed_modes = frozenset({"dev"})
    input_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300, "default": 60},
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    def check_arguments(self, arguments: dict[str, Any]) -> None:
        try:
            command = shlex.split(str(arguments["command"]))
        except ValueError as exc:
            raise ToolError(f"Command cannot be parsed: {exc}") from None
        operators = sorted({token for token in command if token in SHELL_OPERATOR_TOKENS})
        if operators:
            raise ToolError(
                f"Shell operators are not supported: {' '.join(operators)}. "
                "The command runs without a shell: make one call for each command."
            )
        if command and command[0] == "cd":
            raise ToolError(
                "cd is not supported: the command already runs in the project root. "
                "Use paths relative to the project root."
            )

    def call_risk(self, arguments: dict[str, Any], project_root: Path | None) -> RiskLevel:
        """A plain read-only command inside the project needs no approval."""
        command = str(arguments.get("command", ""))
        if project_root is not None and trusted_local_command(command, project_root):
            return RiskLevel.read_only
        return self.risk_level

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        self.check_arguments(arguments)
        command = shlex.split(str(arguments["command"]))
        if not command:
            raise ToolError("Command is empty")
        program = Path(command[0]).name.lower().removesuffix(".exe")
        if restricted_files.get() and program in {"git", "git-commit", "git-push"}:
            from agent.tools.git_actions import execute_git, parse_git

            return await execute_git(context, parse_git([program, *command[1:]]))
        if context.isolated_commands:
            from agent.isolated_checks import command_copy, python_command

            python = python_command(command[0])
            async with command_copy(context, python=python) as isolated:
                result = await self._run(isolated, arguments, command)
            result["workspace"] = "disposable_copy"
            if python:
                result["python_environment"] = "configured" if context.python_env else "stdlib"
                if not context.python_env and "No module named" in result["stderr"]:
                    result["hint"] = (
                        "В копии доступна стандартная библиотека Python. Для сторонних пакетов "
                        "нужно доверенное окружение AGENT_AUTONOMY_PYTHON_ENVS. "
                        "По этой ошибке нельзя судить о зависимостях оригинала."
                    )
        else:
            result = await self._run(context, arguments, command)
        for key in ("stdout", "stderr"):
            result[key] = redact_project_text(result[key])
        return result

    async def _run(
        self, context: ToolContext, arguments: dict[str, Any], command: list[str]
    ) -> dict[str, Any]:
        trusted_path = trusted_program_path(command[0])
        if trusted_path is not None:
            command[0] = trusted_path
        safe_environment = {
            name: os.environ[name]
            for name in (
                "PATH",
                "HOME",
                "USER",
                "LOGNAME",
                "LANG",
                "LC_ALL",
                "TERM",
                "TMPDIR",
                "TMP",
                "TEMP",
                "SYSTEMROOT",
                "COMSPEC",
                "PATHEXT",
            )
            if name in os.environ
        }
        if context.sandbox is not None:
            try:
                sandboxed = prepare_sandbox(
                    context.sandbox, context.project_root, context.session_id
                )
            except SandboxUnavailableError as exc:
                raise ToolError(str(exc)) from exc
            if sandboxed is not None:
                prefix, overrides = sandboxed
                command = [*prefix, *command]
                safe_environment.update(overrides)
                if context.sandbox.hidden_project is not None and context.python_env:
                    safe_environment["VIRTUAL_ENV"] = str(context.python_env)
                    safe_environment["PATH"] = (
                        str(context.python_env / "bin") + os.pathsep + overrides["PATH"]
                    )
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=context.project_root,
            # No inherited input: the command must not read the terminal of the agent.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=safe_environment,
            start_new_session=os.name == "posix",
        )

        async def read_stream(stream: asyncio.StreamReader | None) -> tuple[bytes, bool]:
            if stream is None:
                return b"", False
            collected = bytearray()
            truncated = False
            while chunk := await stream.read(8192):
                remaining = MAX_COMMAND_OUTPUT - len(collected)
                if remaining > 0:
                    collected.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
                    _kill_process_tree(process)
            return bytes(collected), truncated

        try:
            stdout_result, stderr_result, _returncode = await asyncio.wait_for(
                asyncio.gather(
                    read_stream(process.stdout),
                    read_stream(process.stderr),
                    process.wait(),
                ),
                timeout=int(arguments.get("timeout_seconds", 60)),
            )
        except TimeoutError:
            _kill_process_tree(process)
            await process.wait()
            raise ToolError("Command timed out") from None
        except asyncio.CancelledError:
            # Stop/shutdown cancels the task; the command must not outlive the session.
            _kill_process_tree(process)
            with suppress(Exception):
                await asyncio.shield(process.wait())
            raise
        finally:
            if context.sandbox and context.sandbox.hidden_project is not None:
                _kill_process_tree(process)
        stdout, stdout_truncated = stdout_result
        stderr, stderr_truncated = stderr_result
        return {
            "exit_code": process.returncode,
            "stdout": stdout.decode(errors="replace"),
            "stderr": stderr.decode(errors="replace"),
            "truncated": stdout_truncated or stderr_truncated,
        }


BUILTIN_TOOLS: tuple[Tool, ...] = (
    ListDirTool(),
    ReadFileTool(),
    SearchFilesTool(),
    GlobTool(),
    ReadManyTool(),
    WriteFileTool(),
    EditFileTool(),
    MultiEditTool(),
    RemoveFileTool(),
    ShellTool(),
)
