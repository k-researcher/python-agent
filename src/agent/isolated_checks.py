"""Provide the same filtered project files to local checks and the fixed test image."""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
import tarfile
import tempfile
import venv
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.redaction import redact_project_text
from agent.safe_fs import project_fs
from agent.sandbox import SandboxUnavailableError, available, session_temp_dir
from agent.security import restricted_path
from agent.tools.base import ToolContext, ToolError

MAX_TOTAL = 64 * 1024 * 1024


def _sources(root: Path) -> Iterator[tuple[Path, bytes, int]]:
    """Read bounded, regular text files. Never follow links into a different tree."""
    fs = project_fs(root)
    count = total = 0
    for directory, dirs, files in os.walk(root):
        folder = Path(directory)
        dirs[:] = [
            d
            for d in dirs
            if d not in {"vendor", "__pycache__", "dist"}
            and not restricted_path((folder / d).relative_to(root))
            and not (folder / d).is_symlink()
        ]
        for name in files:
            path = folder / name
            relative = path.relative_to(root)
            if restricted_path(relative) or path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if info.st_nlink != 1:
                raise ToolError("В тестовой копии обнаружена жёсткая ссылка")
            try:
                data = fs.read_text(str(relative), max_bytes=4_000_000, single_link=True).encode()
            except ToolError as exc:
                if isinstance(exc.__cause__, UnicodeDecodeError):
                    continue
                raise
            count += 1
            total += len(data)
            if total > MAX_TOTAL or count > 10000:
                raise ToolError("Превышен размер тестовой копии")
            yield relative, data, 0o700 if info.st_mode & 0o100 else 0o600
    if not count:
        raise ToolError("Тестовая копия пуста или слишком велика")


def snapshot(root: Path) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for relative, data, mode in _sources(root):
            entry = tarfile.TarInfo(relative.as_posix())
            entry.size = len(data)
            entry.mode = mode
            archive.addfile(entry, io.BytesIO(data))
    if output.tell() > MAX_TOTAL:
        raise ToolError("Тестовая копия пуста или слишком велика")
    return output.getvalue()


def _copy_sources(root: Path, work: Path, *, clean_python: bool = False) -> None:
    work.mkdir(mode=0o700)
    for relative, data, mode in _sources(root):
        dest = work / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
        dest.chmod(mode)
    if clean_python:
        # No pip, project binaries, activation hooks or paths from the original venv.
        venv.EnvBuilder(symlinks=True, with_pip=False).create(work / ".venv")


def python_command(program: str) -> bool:
    """Recognize the Python entry points that a fresh venv can actually provide."""
    path = Path(program)
    return path.parent in (Path("."), Path(".venv/bin")) and path.name in {
        "python",
        "python3",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
    }


@asynccontextmanager
async def command_copy(context: ToolContext, *, python: bool = False) -> AsyncIterator[ToolContext]:
    """Only the disposable copy and its private scratch directory are writable."""
    policy = context.sandbox
    if not policy or policy.temp_root is None or not available():
        raise ToolError(
            "Изоляция недоступна. Команда не запускалась. Для чтения используйте "
            "search_files или read_file, для тестов — run_checks с настроенным образом."
        )
    root = context.project_root
    try:
        parent = session_temp_dir(policy.temp_root, context.session_id, root)
    except SandboxUnavailableError as exc:
        raise ToolError(str(exc)) from exc
    with tempfile.TemporaryDirectory(dir=parent, prefix="check-") as tmp:
        work = Path(tmp) / "project"
        task = asyncio.create_task(
            asyncio.to_thread(
                _copy_sources, root, work, clean_python=python and context.python_env is None
            )
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        # Only an operator may add a dependency environment. Never derive host access
        # from a symlink, pyvenv.cfg or executable in the source tree.
        runtime = policy.runtime_read_paths
        env = context.python_env
        if env is not None:
            if (
                not env.is_absolute()
                or env.resolve() != env
                or env.is_relative_to(root)
                or root.is_relative_to(env)
                or parent.is_relative_to(env)
                or not (env / "pyvenv.cfg").is_file()
                or not (env / "bin/python").is_file()
            ):
                raise ToolError("Проверьте путь к доверенному окружению Python вне проекта")
            (work / ".venv").symlink_to(env, target_is_directory=True)
            runtime = (str(env), *runtime)
        isolated = replace(
            policy,
            temp_root=Path(tmp) / "scratch",
            mode="required",
            project_access="normal",
            allow_network=False,
            extra_read_paths=(),
            hidden_project=root,
            runtime_read_paths=runtime,
        )
        yield replace(
            context,
            project_root=work,
            sandbox=isolated,
            isolated_commands=False,
            python_env=work / ".venv" if python or env is not None else None,
        )


async def test_project(context: ToolContext) -> dict[str, Any]:
    image = context.test_image or ""
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ToolError("Оператор не назначил локальный образ тестов для этого проекта")
    content = await asyncio.to_thread(snapshot, context.project_root)
    name = "agent-check-" + uuid4().hex
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=10001:10001",
        "--pids-limit=128",
        "--memory=1g",
        "--cpus=2",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=256m",
        "--workdir=/tmp",
        image,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None and proc.stdin is not None
    result = bytearray()
    try:
        async with asyncio.timeout(180):
            proc.stdin.write(content)
            proc.stdin.close()
            while chunk := await proc.stdout.read(8192):
                result.extend(chunk)
                if len(result) > 100_000:
                    raise ToolError("Превышен лимит вывода проверки")
            await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
            cleanup = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(cleanup.wait(), 15)
            await proc.communicate()
    if proc.returncode == 125:
        raise ToolError("Не удалось запустить тестовый контейнер")
    return {
        "results": [
            {
                "kind": "test",
                "exit_code": proc.returncode,
                "stdout": redact_project_text(result.decode(errors="replace")),
                "stderr": "",
                "truncated": False,
            }
        ]
    }
