"""Translate a restricted Git command into a project rule and a fixed invocation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent.redaction import redact_project_text
from agent.safe_fs import project_fs
from agent.security import restricted_path
from agent.tools.base import RiskLevel, Tool, ToolContext, ToolError
from agent.tools.git_tools import (
    GitStatusTool,
    _filter_diff_output,
    _pathspec,
    _run_git,
    run_diff,
)


@dataclass
class GitAction:
    rule: str
    args: list[str]
    paths: list[str]


def index_action(arguments: dict[str, Any]) -> GitAction:
    paths = arguments["paths"]
    if not 1 <= len(paths) <= 100:
        raise ToolError("Укажите от 1 до 100 отдельных файлов.")
    return GitAction("git_index", ["add" if arguments["action"] == "stage" else "reset"], paths)


def parse_git(words: list[str]) -> GitAction:
    """No Git config overrides, aliases, arbitrary flags or shell expansions."""
    args = words[1:]
    if words[0].startswith("git-"):
        args = [words[0][4:], *args]
    if args[:2] == ["-C", "."]:
        args = args[2:]
    if args[:1] == ["--no-pager"]:
        args = args[1:]
    if not args:
        raise ToolError("Укажите команду Git.")
    verb, *rest = args
    if verb in {"commit", "push", "merge", "rebase", "cherry-pick", "tag"}:
        rule = {"commit": "commit", "push": "push"}.get(verb, "history")
        return GitAction(rule, args, [])
    if verb == "restore" and rest[:1] in (["--staged"], ["-S"]):
        verb, rest = "reset", rest[1:]
        if rest[:1] != ["--"]:
            rest.insert(0, "--")
    if verb == "reset" and rest[:1] == ["HEAD"]:
        rest = rest[1:]
    if verb == "clean" or (verb == "reset" and rest[:1] != ["--"]):
        return GitAction("git_reset", args, [])
    if verb in {"add", "reset"}:
        if verb == "add" and rest in (["-A"], ["--all"], ["."], ["--", "."], ["-A", "."], ["-u"]):
            return GitAction("git_bulk", args, [])
        if rest[:1] == ["--"]:
            rest = rest[1:]
        return index_action({"action": "stage" if verb == "add" else "unstage", "paths": rest})
    if verb in {"restore", "switch", "checkout"}:
        raise ToolError(
            "Для снятия с индекса используйте git restore --staged -- файл. Удаление — remove_file."
        )
    flags = {
        "status": {
            "--short",
            "-s",
            "-sb",
            "--branch",
            "-b",
            "--porcelain",
            "--porcelain=v1",
            "-u",
            "--untracked-files=all",
        },
        "diff": {
            "--cached",
            "--staged",
            "--stat",
            "--numstat",
            "--shortstat",
            "--name-only",
            "--name-status",
            "--check",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "-U0",
            "-U3",
            "-U5",
        },
        "log": {
            "--oneline",
            "--graph",
            "--decorate",
            "--all",
            "--no-color",
            "--stat",
            "--name-only",
        },
        "show": {"--stat", "--name-only", "--oneline", "--no-color", "--no-patch", "-s"},
        "branch": {"--show-current", "--list", "-a", "-v", "-vv"},
        "rev-parse": {"--show-toplevel", "--abbrev-ref", "--short", "--verify"},
        "ls-files": {
            "--cached",
            "--modified",
            "--deleted",
            "--others",
            "--exclude-standard",
            "--stage",
            "-s",
        },
    }
    if verb not in flags:
        raise ToolError("Команда недоступна. Используйте git_status, git_diff, git_log и git_show.")
    options = [verb]
    paths = []
    while rest:
        arg = rest.pop(0)
        if arg == "--" and verb not in {"branch", "rev-parse"}:
            paths = rest
            break
        if arg in flags[verb]:
            options.append(arg)
        elif verb == "log" and arg == "-n" and rest and re.fullmatch(r"\d{1,3}", rest[0]):
            options.append("-" + rest.pop(0))
        elif (verb == "log" and re.fullmatch(r"(?:-n?|--max-count=)\d{1,3}", arg)) or (
            verb in {"log", "show", "rev-parse", "diff"} and re.fullmatch(r"[\w@][\w./~^@-]*", arg)
        ):
            options.append(arg)
        else:
            raise ToolError("Недопустимый параметр Git. Пути указывайте после --.")
    if verb == "show":
        revisions = [arg for arg in options[1:] if not arg.startswith("-")]
        if len(revisions) > 1:
            raise ToolError("Укажите один коммит.")
        if revisions:
            options[options.index(revisions[0])] += "^{commit}"
    if verb in {"log", "show", "diff"}:
        options[1:1] = ["--no-color", "--no-ext-diff", "--no-textconv"]
    return GitAction("git_read", options, paths)


def commit_version(root: Path) -> str:
    """Bind a commit approval to the staged content and the current HEAD."""
    git = root / ".git"
    digest = hashlib.sha256()

    def read_metadata(path: Path) -> bytes:
        if path.resolve() != path:
            raise ToolError("Небезопасная структура Git.")
        if not path.exists():
            digest.update(b"missing")
            return b""
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ToolError("Небезопасная структура Git.")
        # Bound the synchronous approval preview; never read arbitrary project data.
        with path.open("rb") as stream:
            data = stream.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            raise ToolError("Слишком большой индекс или метаданные Git.")
        digest.update(hashlib.sha256(data).digest())
        return data

    read_metadata(git / "index")
    head = read_metadata(git / "HEAD")
    if head.startswith(b"ref: "):
        try:
            ref = Path(head[5:].decode("utf-8").strip())
        except UnicodeDecodeError as exc:
            raise ToolError("Некорректная ссылка HEAD.") from exc
        if not ref.parts or ref.parts[0] != "refs" or ".." in ref.parts:
            raise ToolError("Некорректная ссылка HEAD.")
        if not read_metadata(git / ref):
            read_metadata(git / "packed-refs")
    return digest.hexdigest()


def validate_paths(root: Path, action: GitAction, area: list[str] | None = None) -> str:
    digest = hashlib.sha256()
    for raw in action.paths:
        path = Path(raw)
        dest = root / path
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or restricted_path(path)
            or raw.startswith(("-", "~"))
            or any(c in raw for c in "*?[\0\n\r")
            or dest.resolve() != dest
            or (dest.is_file() and dest.stat().st_nlink != 1)
        ):
            raise ToolError("Недопустимый путь Git или защищённый файл.")
        if action.rule == "git_read":
            continue
        if area is not None and not any(path.is_relative_to(entry) for entry in area):
            raise ToolError("Файл вне разрешённой области записи проекта")
        if dest.exists() and not dest.is_file():
            raise ToolError(
                "Нужны отдельные файлы. Для массового добавления используйте git add -A."
            )
        if action.args[0] == "add" and dest.is_file():
            text = project_fs(root).read_text(raw, max_bytes=2_000_000, single_link=True)
            if "\0" in text or redact_project_text(text) != text:
                raise ToolError("В файле обнаружены возможные секреты или двоичные данные.")
            digest.update(hashlib.sha256(text.encode()).digest())
        else:
            digest.update(b"-")
    return digest.hexdigest()


async def index_paths(context: ToolContext, args: list[str]) -> list[str]:
    result = await _run_git(context, ["ls-files", "-z", *args])
    if result["truncated"] or "[REDACTED]" in result["stdout"] or "\ufffd" in result["stdout"]:
        raise ToolError("Не удалось безопасно определить список файлов.")
    return list(dict.fromkeys(filter(None, result["stdout"].split("\0"))))


def critical_args(action: GitAction) -> list[str]:
    verb, *params = action.args
    ref = r"[a-zA-Z0-9_][\w./-]*"
    if verb == "commit" and len(params) == 2 and params[0] == "-m":
        return ["commit", "--no-gpg-sign", *params]
    if verb == "clean" and params in (["-fd"], ["-df"], ["-f"]):
        return action.args
    if verb == "reset" and params in (["--hard"], ["--hard", "HEAD"]):
        return action.args
    if verb == "merge" and params[:1] == ["--ff-only"]:
        params = params[1:]
    if (
        verb == "push"
        and len(params) <= 2
        and all(re.fullmatch(ref, x) and ".." not in x for x in params)
    ):
        return action.args
    if len(params) == 1 and re.fullmatch(ref, params[0]):
        if verb == "merge":
            return ["merge", "--ff-only", *params]
        if verb in {"tag", "cherry-pick", "rebase"}:
            return action.args
    raise ToolError("Эти параметры Git требуют ручного выполнения владельцем.")


async def execute_git(context: ToolContext, action: GitAction) -> dict[str, Any]:
    root = context.project_root
    args = action.args
    verb = args[0]
    if action.rule == "git_read":
        validate_paths(root, action)
        if verb == "status" and not action.paths and len(args) == 1:
            import json

            return {
                "stdout": json.dumps(
                    await GitStatusTool().execute(context, {}), ensure_ascii=False
                ),
                "stderr": "",
                "truncated": False,
                "exit_code": 0,
            }
        if verb in {"diff", "show", "log", "ls-files", "status"}:
            args = [*args, *_pathspec(action.paths)]
        if verb == "diff":
            result = await run_diff(context, args)
            return {
                "stdout": result["diff"],
                "stderr": "",
                "exit_code": result.get("exit_code", 0),
                "truncated": result["truncated"],
            }
        result = await _run_git(context, args)
        if verb in {"show", "log"}:
            result["stdout"] = _filter_diff_output(result["stdout"])
        return result
    policy = context.sandbox
    git = root / ".git"
    if not policy or not git.is_dir() or git.resolve() != git or (git / "commondir").exists():
        raise ToolError("Для записи нужен обычный репозиторий в корне проекта и песочница.")
    policy = replace(policy, mode="required", project_access="read", git_access="none")
    context = replace(context, sandbox=replace(policy, allow_network=False))
    for name in ("index", "objects", "config", "HEAD", "refs"):
        p = git / name
        if p.is_symlink() or (p.is_file() and p.stat().st_nlink != 1):
            raise ToolError("Небезопасная структура Git.")
    # Repository filters and custom merge drivers may start other programs with Git's rights.
    check = await _run_git(
        context,
        [
            "config",
            "--name-only",
            "--get-regexp",
            r"^(filter\..*|merge\..*\.driver|core\.worktree|core\.sshcommand|core\.splitindex|"
            r"credential\..*|core\.alternaterefscommand)$",
        ],
        allowed_codes=(0, 1),
    )
    if check["exit_code"] != 1:
        raise ToolError("В репозитории настроены дополнительные обработчики Git.")
    if action.rule == "git_bulk":
        options = ["--modified", "--deleted"]
        if "-u" not in args:
            options.extend(["--others", "--exclude-standard"])
        files = await index_paths(context, options)
        if not files:
            return {"stdout": "", "stderr": "", "exit_code": 0, "truncated": False}
        action = index_action({"action": "stage", "paths": files})
        args = action.args
    if action.rule == "git_index":
        version = validate_paths(root, action)
        if context.reviewed_version and context.reviewed_version != version:
            raise ToolError("Содержимое файла изменилось.")
        tracked = await index_paths(context, ["--", *action.paths])
        requested = {str(Path(p)) for p in action.paths}
        if any(file not in requested for file in tracked):
            raise ToolError("Нельзя менять целую папку как отдельный файл.")
        args = ["--literal-pathspecs", *args, "--", *action.paths]
        policy = replace(policy, project_access="read", git_access="index", allow_network=False)
    else:
        args = critical_args(action)
        if action.rule == "push" and not policy.allow_network:
            raise ToolError("Сеть запрещена настройками песочницы сервера.")
        tree = action.rule in {"history", "git_reset"} and verb != "tag"
        policy = replace(
            policy,
            project_access="approved" if tree else "read",
            git_access="tree" if tree else "refs",
            allow_network=action.rule == "push",
        )
    if (
        action.rule == "commit"
        and context.reviewed_version
        and context.reviewed_version != commit_version(root)
    ):
        raise ToolError("Индекс или HEAD изменились. Запросите согласование коммита заново.")
    result = await _run_git(replace(context, sandbox=policy), args)
    if action.rule == "git_index":
        result["paths"] = action.paths
    return result


class GitIndexTool(Tool):
    name = "git_index"
    description = (
        "Stage or unstage only the named project files. Preserve unrelated staged "
        "changes. Verify with git_diff(staged=true). Never commits or changes working files."
    )
    allowed_modes = frozenset({"dev"})
    risk_level = RiskLevel.local_write
    input_schema = {
        "type": "object",
        "properties": {
            "action": {"enum": ["stage", "unstage"], "type": "string"},
            "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 100},
        },
        "required": ["action", "paths"],
        "additionalProperties": False,
    }

    async def execute(self, context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
        return await execute_git(context, index_action(arguments))
