"""Project policy evaluated by the server, independently of model instructions."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.models import Approval, Project, Session, ToolCall
from agent.security import restricted_path
from agent.tools.base import RiskLevel, ToolContext, ToolError, source_digest
from agent.tools.git_actions import commit_version, index_action, parse_git, validate_paths
from agent.tools.patch_tools import apply_hunks, parse_unified_diff, preview_lines

Action = Literal["allow", "ask", "deny"]
READS = {"read_file", "read_many", "list_dir", "search_files", "glob", "excel_read", "excel_sheets"}
WRITES = {"write_file", "edit_file", "edit_by_lines", "multi_edit", "apply_patch", "remove_file"}
GIT_READS = {"git_status", "git_diff", "git_log", "git_show"}
LOCAL = {"agent_status", "todo_read", "todo_write"}
# Rules under which a call cannot change a file of the project: a read, a command in a
# disposable copy, or an internal list. Such a call does not delay an independent read.
WITHOUT_EFFECT = {"read", "git_read", "internal", "checks", "copy"}
LIFETIME = timedelta(minutes=15)


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    revision: str = ""
    read: Action = "allow"
    edit: Action = "allow"
    checks: Action = "allow"
    git_read: Action = "allow"
    delete: Action = "ask"
    overwrite: Action = "ask"
    shell: Action = "ask"
    external: Action = "ask"
    git_index: Action = "allow"
    git_bulk: Action = "ask"
    commit: Action = "ask"
    history: Action = "ask"
    git_reset: Action = "deny"
    push: Action = "deny"
    child: Action = "ask"
    blocked_programs: list[str] = Field(default_factory=list, max_length=64)
    write_paths: list[str] | None = Field(default=None, max_length=128)

    @classmethod
    def saved(cls, raw: dict[str, Any] | None) -> Rules:
        # Existing projects used the commit rule for both commits and history.
        values = dict(raw or {})
        if "commit" in values:
            values.setdefault("history", values["commit"])
        return cls.model_validate(values)

    @field_validator("write_paths")
    @classmethod
    def check_write_paths(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        for value in values:
            path = Path(value)
            if (
                not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or value.startswith("~")
                or "\x00" in value
                or restricted_path(path)
            ):
                raise ValueError("Укажите относительный путь внутри проекта")
        return sorted({str(Path(value)) for value in values})

    @field_validator("blocked_programs")
    @classmethod
    def check_programs(cls, values: list[str]) -> list[str]:
        import re

        if any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]{0,63}", value) for value in values):
            raise ValueError("Укажите имена программ без путей и параметров")
        return sorted({value.lower().removesuffix(".exe") for value in values})


def target(root: Path, path: str) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        try:
            raw = raw.relative_to(root)
        except ValueError as exc:
            raise ToolError("Путь вне проекта") from exc
    if ".." in raw.parts or restricted_path(raw) or raw.parts and raw.parts[0].startswith("~"):
        raise ToolError("Защищённый путь или выход из проекта")
    dest = root / raw
    if dest.resolve() != dest or (dest.is_file() and dest.stat().st_nlink > 1):
        raise ToolError("Доступ через ссылку запрещён")
    return dest


def file_rule(root: Path, name: str, args: dict[str, Any]) -> str:
    if name == "apply_patch":
        patches = parse_unified_diff(args["patch"])
        for patch in patches:
            for path in (patch.old_path, patch.new_path):
                if path is not None:
                    target(root, path)
        if any(p.new_path is None for p in patches):
            return "delete"
        if len(patches) > 10 or any(
            h.old_lines and not h.new_lines for p in patches for h in p.hunks
        ):
            return "overwrite"
        return "edit"
    if name == "read_many":
        for path in args["paths"]:
            target(root, path)
        return "read"
    dest = target(root, args.get("path", "."))
    if name in READS:
        if name == "glob" and ".." in Path(args["pattern"]).parts:
            raise ToolError("Шаблон выходит из проекта")
        return "read"
    if name == "remove_file":
        return "delete"
    if name == "write_file" and dest.exists():
        return "overwrite"
    if name == "edit_by_lines" and not args["new_text"].strip():
        return "overwrite"
    if name in {"edit_file", "multi_edit"}:
        edits = args["edits"] if name == "multi_edit" else [args]
        if len(edits) > 10 or any(
            edit.get("replace_all") or not edit["new_text"].strip() for edit in edits
        ):
            return "overwrite"
    return "edit"


def substantial_change(before: str, after: str) -> bool:
    """Catch erasure and broad replacement through a nominally small edit."""
    old, new = before.strip(), after.strip()
    if not old or old in new:
        return False
    if not new or len(new) * 2 < len(old):
        return True
    lines = old.splitlines()
    if len(lines) == 1:
        # Keep ordinary substitutions in short assignments automatic.
        shared = len(os.path.commonprefix([old, new])) + len(
            os.path.commonprefix([old[::-1], new[::-1]])
        )
        return shared * 2 < len(old)
    removed = sum((Counter(lines) - Counter(new.splitlines())).values())
    return removed == len(lines) or removed > 100 or (removed >= 2 and removed * 2 >= len(lines))


def write_targets(name: str, args: dict[str, Any]) -> list[str]:
    """Project paths that a write call can change."""
    if name == "apply_patch":
        return [p.old_path or p.new_path or "" for p in parse_unified_diff(args["patch"])]
    path = args.get("path")
    return [path] if isinstance(path, str) else []


def _review_write(
    rules: Rules, root: Path, name: str, args: dict[str, Any], rule: str
) -> tuple[set[str], str]:
    """Bind the decision to the targets and the source text used for the preview.

    A patch may delete one file and rewrite another. Every rule it touches is returned,
    and the caller applies the strictest of them.
    """
    from agent.safe_fs import apply_text_edits, project_fs

    fs = project_fs(root)
    patches = parse_unified_diff(args["patch"]) if name == "apply_patch" else []
    paths = write_targets(name, args)
    digest = hashlib.sha256()
    applied = {rule}
    if patches and len(patches) > 10:
        applied.add("overwrite")
    for index, path in enumerate(paths):
        if not path:
            raise ToolError("Не указан путь изменения")
        dest = target(root, path)
        relative = dest.relative_to(root)
        if rules.write_paths is not None and not any(
            relative.is_relative_to(allowed) for allowed in rules.write_paths
        ):
            raise ToolError("Файл вне разрешённой области записи проекта")
        if patches and patches[index].new_path not in (None, path):
            raise ToolError("Для переименования нужно отдельное подтверждение удаления")
        if not dest.exists():
            digest.update(source_digest(None))
            continue
        old = fs.read_text(str(relative), max_bytes=1_000_000, single_link=True)
        digest.update(source_digest(old))
        if patches:
            patch = patches[index]
            if patch.new_path is None:
                continue
            if any(h.old_lines and not h.new_lines for h in patch.hunks):
                applied.add("overwrite")
                continue
            new = apply_hunks(old, patch.hunks, path=str(relative))
        elif rule == "edit" and name == "edit_by_lines":
            new, _, _ = preview_lines(
                old,
                args["start_line"],
                args["end_line"],
                args["new_text"],
                args.get("expected_old_text"),
            )
        elif rule == "edit" and name in {"edit_file", "multi_edit"}:
            edits = args["edits"] if name == "multi_edit" else [args]
            new, _ = apply_text_edits(
                old, [(edit["old_text"], edit["new_text"], False) for edit in edits]
            )
        else:
            continue
        if substantial_change(old, new):
            applied.add("overwrite")
    return applied, digest.hexdigest()


def classify(root: Path, name: str, args: dict[str, Any], risk: str) -> str:
    if name in READS | WRITES:
        return file_rule(root, name, args)
    if name == "git_index":
        return "git_index"
    if name in GIT_READS:
        for path in args.get("paths", []):
            target(root, path)
        return "git_read"
    if name in LOCAL:
        return "internal"
    if name == "read_skill":
        return "read"
    if name == "run_agent":
        return "child"
    if name == "run_checks":
        return "checks"
    if name != "shell":
        return "external"

    words = shlex.split(args["command"])
    if not words:
        raise ToolError("Пустая команда")
    program = Path(words[0]).name.lower().removesuffix(".exe")
    if program in {"git", "git-commit", "git-push"}:
        return parse_git([program, *words[1:]]).rule
    if program in {"rm", "rmdir", "unlink", "del", "remove-item"}:
        return "delete"
    if risk == RiskLevel.read_only.value:
        for arg in words[1:]:
            if not arg.startswith("-") and restricted_path(Path(arg)):
                raise ToolError("Защищённый путь")
        return "read"
    if risk == RiskLevel.process_execution.value:
        return "copy"
    return "shell"


def stamp(
    rules: Rules,
    project: Project,
    name: str,
    args: dict[str, Any],
    risk: str,
    session_id: str,
    call_id: str,
) -> dict[str, str] | None:
    if not rules.enabled:
        return None
    root = Path(project.root_path)
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ToolError("Изменился корень проекта")
    rule = classify(root, name, args, risk)
    program = ""
    if name == "shell":
        program = Path(shlex.split(args["command"])[0]).name.lower().removesuffix(".exe")
        if rule == "delete" and program not in rules.blocked_programs:
            # A command never changes the project: the refusal names the file tool instead
            # of an approval that could not be carried out.
            raise ToolError(
                "Команды терминала не меняют проект. Для удаления файла используйте "
                "remove_file. Сброс изменений в Git агенту недоступен: сообщите об этом "
                "владельцу."
            )
    applied = {rule}
    version = None
    if rule == "git_index":
        operation = (
            index_action(args) if name == "git_index" else parse_git(shlex.split(args["command"]))
        )
        version = validate_paths(root, operation, rules.write_paths)
    if rules.write_paths is not None and rule in {"git_bulk", "history", "git_reset"}:
        raise ToolError("У проекта ограничена область записи. Укажите отдельные файлы.")
    if name in WRITES:
        applied, version = _review_write(rules, root, name, args, rule)
        for candidate in ("delete", "overwrite"):
            if candidate in applied:
                rule = candidate
                break
    if rule in {"copy", "checks"}:
        # A disposable check needs both read and execution rights.
        action = max((rules.read, rules.checks), key=("allow", "ask", "deny").index)
    elif rule == "internal":
        action = "allow"
    else:
        action = max((getattr(rules, item) for item in applied), key=("allow", "ask", "deny").index)
    if (
        action == "allow"
        and rule in {"read", "git_read"}
        and risk != "read_only"
        and not (name == "shell" and rule == "git_read")
    ):
        action = "ask"
    if name == "shell":
        if program in rules.blocked_programs:
            rule, action = "blocked_programs", "deny"
        elif rule == "copy" and rules.shell == "deny":
            action = "deny"
    if (name in GIT_READS or name == "git_index") and "git" in rules.blocked_programs:
        rule, action = "blocked_programs", "deny"
    if name == "apply_patch" and rules.edit == "deny":
        action = "deny"
    if rule == "overwrite" and rules.edit == "deny":
        action = "deny"
    if rule == "commit" and action != "deny":
        version = commit_version(root)
    payload = [project.id, str(root), session_id, call_id, name, args, risk, rules.revision]
    if version:
        payload.append(version)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    result = {"rule": rule, "decision": action, "revision": rules.revision, "hash": digest}
    if version:
        result["version"] = version
    return result


async def current_policy(db: AsyncSession, session: Session) -> Rules:
    raw = (
        await db.execute(select(Project.autonomy).where(Project.id == session.project_id))
    ).scalar_one()
    return Rules.saved(raw)


def independent_read(root: Path, call: ToolCall, changes: set[Path]) -> bool:
    """Only run local reads that cannot observe an earlier pending change."""
    args = call.arguments
    paths = args["paths"] if call.name == "read_many" else [args.get("path", ".")]
    return not any(
        (root / path).is_relative_to(change) or change.is_relative_to(root / path)
        for path in paths
        for change in changes
    )


async def check_repeat(db: AsyncSession, session: Session, name: str, args: dict[str, Any]) -> None:
    def comparable(arguments: dict[str, Any]) -> dict[str, Any]:
        # Work with the lexical project path. Do not resolve a new symlink on a retry.
        if name in WRITES | READS and isinstance(arguments.get("path"), str):
            path = Path(session.project.root_path) / arguments["path"]
            return {**arguments, "path": str(path)}
        return arguments

    previous = await db.scalars(
        select(ToolCall.arguments)
        .join(Approval)
        .where(
            ToolCall.session_id == session.id,
            ToolCall.name == name,
            Approval.generation == session.run_generation,
            Approval.status.in_(("pending", "rejected")),
        )
    )
    requested = comparable(args)
    if any(comparable(item) == requested for item in previous):
        raise ToolError(
            "Это действие уже запрошено или отклонено. Не повторяйте его. "
            "Продолжите независимую работу или сообщите об ограничении."
        )


async def recheck(db: AsyncSession, session: Session, call: ToolCall) -> bool:
    rules = await current_policy(db, session)
    if not rules.enabled and call.policy_stamp is None:
        return False
    current = stamp(
        rules, session.project, call.name, call.arguments, call.risk_level, session.id, call.id
    )
    if current is None:
        raise ToolError("Автономный режим выключен. Запросите действие заново.")
    decision = current["decision"]
    if decision == "deny" or current != call.policy_stamp:
        raise ToolError("Изменились права, путь или параметры. Запросите действие заново.")
    if decision == "ask":
        approval = call.approval
        if (
            not approval
            or approval.status != "approved"
            or not approval.resolved_at
            or datetime.now(UTC) - approval.resolved_at.replace(tzinfo=UTC) > LIFETIME
        ):
            raise ToolError("Нет действующего подтверждения на это действие")
    return True


def limit_context(context: ToolContext, call: ToolCall) -> ToolContext:
    policy = call.policy_stamp or {}
    sandbox = context.sandbox
    if sandbox is None:
        raise ToolError("Нет настроек изоляции проекта")
    # The Git runner grants narrow additional rights only after validating the command.
    return replace(
        context,
        sandbox=replace(
            sandbox,
            mode="required",
            allow_network=policy.get("rule") == "push" and sandbox.allow_network,
            extra_read_paths=(),
            project_access="read",
        ),
        isolated_commands=policy.get("rule") in {"checks", "copy"},
        reviewed_version=policy.get("version"),
        create_only=call.name == "write_file" and policy.get("rule") == "edit",
    )
