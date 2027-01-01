"""Bounded, generation-local tool observations. Never export the private window."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent.autonomy import GIT_READS, READS, WRITES

WINDOW = 20
WARNING = (
    "Повтор без новых данных. Измени способ проверки, выбери другой диапазон или "
    "исправь параметры. Если продолжить нельзя, сообщи об ограничении. "
    "Не повторяй тот же вызов и не обходи ограничения."
)
REASONS = {
    "repeated_error": "Повторяется ошибка инструмента.",
    "repeated_result": "Повторные вызовы не дают новых данных.",
    "no_progress": "Серия действий без новых данных.",
    "invalid_tool_call": "Некорректный вызов инструмента.",
    "failed_check": "После нескольких попыток проверка даёт тот же сбой.",
}
_DEFAULTS: dict[str, dict[str, Any]] = {
    "read_file": {"start_line": 1, "max_lines": 500},
    "read_many": {"max_bytes_per_file": 50000},
    "search_files": {"path": ".", "max_results": 50},
    "glob": {"path": ".", "max_results": 200},
    "list_dir": {"path": "."},
}
_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|seconds?)\b")


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.blake2s(encoded, digest_size=16).hexdigest()


def call_key(name: str, arguments: dict[str, Any]) -> str:
    args = {**_DEFAULTS.get(name, {}), **arguments}
    if name in READS | WRITES and isinstance(args.get("path"), str):
        args["path"] = str(Path(args["path"]))
    if name in {"shell", "command"} and isinstance(args.get("command"), str):
        with suppress(ValueError):
            args["command"] = shlex.split(args["command"])
        args.pop("timeout_seconds", None)
    return _digest([name, args])


def _outcome(name: str, result: dict[str, Any]) -> tuple[str, object]:
    output = result.get("output")
    if not result["success"]:
        return "error", result
    if isinstance(output, dict):
        if name == "run_checks":
            checks = output.get("results") or []
            if checks and all(row.get("exit_code") == 0 for row in checks):
                return "check_passed", output
            return "check_failed", output
        if name == "read_many" and all("error" in row for row in output.get("files", [])):
            return "error", output
        if output.get("exit_code", 0) != 0:
            return "error", output
        if name == "read_file" and output.get("end_line", 0) < output.get("start_line", 0):
            # Beyond EOF, ever larger starting offsets do not reveal new lines.
            output = {"path": output.get("path"), "eof": output.get("total_lines")}
        if name == "agent_status":
            output = {
                k: v
                for k, v in output.items()
                if k not in {"observed_at", "seconds_since_activity"}
            }
    if name in WRITES or name == "file":
        return "mutation", output
    if name in READS | GIT_READS:
        return "read", output
    return "result", output


def observe(
    state: dict[str, Any] | None,
    generation: int,
    name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
    now: datetime,
    *,
    invalid_attempt: int = 0,
    invalid_limit: int = 0,
) -> dict[str, Any]:
    """Build a new JSON value so the caller can commit it with the corresponding result."""
    if not state or state["generation"] != generation:
        state = {
            "generation": generation,
            "actions": 0,
            "errors": 0,
            "window": [],
            "started": now.timestamp(),
            "last": None,
            "evidence": None,
            "stagnant_actions": 0,
            "state": "normal",
        }
    key = call_key(name, arguments)
    kind, output = _outcome(name, result)
    failed = kind in {"error", "check_failed"}
    if kind in {"check_failed", "check_passed"} or name in {"shell", "command"}:
        # Elapsed times in test summaries change even for the same failure.
        output = _DURATION.sub("<time>", json.dumps(output, sort_keys=True))
    fingerprint = _digest([kind, output])
    window = state["window"][-(WINDOW - 1) :]
    # A fresh verification after an edit is useful even for an unchanged excerpt.
    history = window
    if kind in {"read", "result", "check_passed"}:
        for i in range(len(window) - 1, -1, -1):
            if window[i]["kind"] == "mutation" and not window[i]["repeat"]:
                history = window[i + 1 :]
                break
    same = [entry for entry in history if entry["key"] == key]
    # A successful check ends a repair cycle. Alternating between two known failures
    # does not, even when edits or a fresh read separate the attempts.
    if failed:
        for i in range(len(same) - 1, -1, -1):
            if same[i]["kind"] not in {"error", "check_failed"}:
                same = same[i + 1 :]
                break
    matches = sum(entry["result"] == fingerprint for entry in same)
    repeated = matches > 0
    # Different limits/aliases can still return exactly the same file and range.
    if name == "read_file" and kind == "read" and isinstance(output, dict) and "path" in output:
        repeated = any(entry["result"] == fingerprint for entry in history)
    if kind == "check_passed" and same and same[-1]["kind"] != kind:
        repeated = False
    progress = not repeated and kind != "error"
    stagnant = 0 if progress else state["stagnant_actions"] + 1
    reason = None
    blocked = False
    if state["state"] == "blocked":
        # Other reads already in flight still count. They cannot reopen a stopped run.
        reason = state["reason"]
        blocked = True
    elif invalid_attempt:
        reason = "invalid_tool_call"
        blocked = invalid_attempt > invalid_limit
    elif failed:
        recent = window[max(0, len(window) - state["stagnant_actions"]) :]
        errors = 1 + sum(entry["key"] == key and entry["kind"] == "error" for entry in recent)
        if kind == "error" and errors >= 2:
            reason = "repeated_error"
            blocked = errors >= 3
        # Identical diagnostics across repair attempts, even with edits in between.
        if kind == "check_failed" or name in {"shell", "command"}:
            failures = matches + 1
            if failures >= 3:
                reason = "failed_check" if kind == "check_failed" else "repeated_error"
                blocked = blocked or failures >= 5
    elif repeated and stagnant >= 2:
        reason = "repeated_result"
        blocked = stagnant >= 4 and state["state"] == "warning"
    if reason is None and (stagnant >= 4 or (stagnant and state["state"] == "warning")):
        reason = "no_progress"
    if stagnant >= 6:
        blocked = True

    window.append({"key": key, "result": fingerprint, "kind": kind, "repeat": repeated})
    return {
        **state,
        "window": window,
        "actions": state["actions"] + 1,
        "errors": state["errors"] + int(failed),
        "stagnant_actions": stagnant,
        "last": now.timestamp() if progress else state["last"],
        "observed": now.timestamp(),
        "evidence": kind if progress else state["evidence"],
        "state": "blocked" if blocked else "warning" if reason else "normal",
        "reason": reason,
    }


def public_progress(
    state: dict[str, Any] | None, generation: int, status: str, now: datetime
) -> dict[str, Any] | None:
    if not state or state.get("generation") != generation:
        return None
    end = now.timestamp() if status in {"pending", "running"} else state["observed"]
    last = state["last"]
    return {
        "actions": state["actions"],
        "repeats": sum(entry["repeat"] for entry in state["window"]),
        "errors": state["errors"],
        "stagnant_actions": state["stagnant_actions"],
        "stagnant_seconds": max(0, int(end - (last if last is not None else state["started"]))),
        "last_progress_at": datetime.fromtimestamp(last, UTC) if last is not None else None,
        "evidence": state["evidence"],
        "state": "normal" if status == "completed" else state["state"],
        "reason": None if status == "completed" else state["reason"],
    }
