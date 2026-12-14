"""Project policy evaluated by the server, independently of model instructions."""

from __future__ import annotations

import hashlib
import json
import shlex
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.models import Project, Session, ToolCall
from agent.security import restricted_path
from agent.tools.base import RiskLevel, ToolContext, ToolError
from agent.tools.patch_tools import parse_unified_diff

Action = Literal["allow", "ask", "deny"]
Manual = Literal["ask", "deny"]
READS = {"read_file", "read_many", "list_dir", "search_files", "glob", "excel_read", "excel_sheets"}
WRITES = {"write_file", "edit_file", "edit_by_lines", "multi_edit", "apply_patch", "remove_file"}
GIT_READS = {"git_status", "git_diff", "git_log", "git_show"}
LOCAL = {"agent_status", "todo_read", "todo_write"}
LIFETIME = timedelta(minutes=15)


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    revision: str = ""
    read: Action = "allow"
    edit: Action = "allow"
    checks: Action = "allow"
    git_read: Action = "allow"
    delete: Manual = "ask"
    overwrite: Manual = "ask"
    shell: Manual = "ask"
    external: Manual = "ask"
    commit: Manual = "deny"
    push: Manual = "deny"
    child: Manual = "ask"
    blocked_programs: list[str] = Field(default_factory=list, max_length=64)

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


def classify(root: Path, name: str, args: dict[str, Any], risk: str) -> str:
    if name in READS | WRITES:
        return file_rule(root, name, args)
    if name in GIT_READS:
        for path in args.get("paths", []):
            target(root, path)
        return "git_read"
    if name in LOCAL:
        return "internal"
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
        verbs = set(words[1:]) | {program.removeprefix("git-")}
        if verbs & {"push", "send-pack"}:
            return "push"
        if verbs & {"commit", "commit-tree", "update-ref", "rebase", "merge", "cherry-pick", "tag"}:
            return "commit"
        if verbs & {"clean", "reset", "restore", "checkout"}:
            return "delete"
    if program in {"rm", "rmdir", "unlink", "del", "remove-item"}:
        return "delete"
    if risk == RiskLevel.read_only.value:
        for arg in words[1:]:
            if not arg.startswith("-") and restricted_path(Path(arg)):
                raise ToolError("Защищённый путь")
        return "read"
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
    action = "allow" if rule == "internal" else getattr(rules, rule)
    if action == "allow" and rule in {"read", "git_read"} and risk != "read_only":
        action = "ask"
    if name == "shell":
        program = Path(shlex.split(args["command"])[0]).name.lower().removesuffix(".exe")
        if program in rules.blocked_programs:
            rule, action = "blocked_programs", "deny"
    if name == "apply_patch" and rules.edit == "deny":
        action = "deny"
    if rule == "overwrite" and rules.edit == "deny":
        action = "deny"
    payload = [project.id, str(root), session_id, call_id, name, args, risk, rules.revision]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"rule": rule, "decision": action, "revision": rules.revision, "hash": digest}


async def current_policy(db: AsyncSession, session: Session) -> Rules:
    raw = (
        await db.execute(select(Project.autonomy).where(Project.id == session.project_id))
    ).scalar_one()
    return Rules.model_validate(raw or {})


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
    access: Literal["read", "approved"] = "read"
    if call.name == "shell" and policy.get("rule") == "delete":
        access = "approved"
    return replace(
        context,
        sandbox=replace(
            sandbox,
            mode="required",
            allow_network=False,
            extra_read_paths=(),
            project_access=access,
        ),
        create_only=call.name == "write_file" and policy.get("rule") == "edit",
    )
