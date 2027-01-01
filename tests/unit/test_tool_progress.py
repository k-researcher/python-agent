"""The clock, tool replies and generation boundaries are deterministic."""

import json
from datetime import UTC, datetime, timedelta

from agent.tool_progress import WINDOW, call_key, observe, public_progress

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_elapsed_time_and_new_evidence_without_writes():
    state = None
    for index, text in enumerate(["alpha", "alpha", "alpha", "beta"]):
        state = observe(
            state,
            7,
            "read_file",
            {"path": "file"},
            {"success": True, "output": {"path": "file", "content": text}},
            NOW + timedelta(seconds=index * 100),
        )
        if index == 2:
            progress = public_progress(state, 7, "running", NOW + timedelta(seconds=210))
            assert progress["state"] == "warning"
            assert progress["repeats"] == progress["stagnant_actions"] == 2
            assert progress["stagnant_seconds"] == 210 and progress["last_progress_at"] == NOW
            assert (
                public_progress(state, 7, "stopped", NOW + timedelta(days=1))["stagnant_seconds"]
                == 200
            )
    assert state["state"] == "normal" and state["stagnant_actions"] == 0
    assert state["last"] == NOW.timestamp() + 300
    assert public_progress(state, 8, "running", NOW) is None
    fresh = observe(state, 8, "shell", {}, {"success": False}, NOW)
    assert fresh["actions"] == 1 and fresh["last"] is None


def test_keys_use_effective_parameters_without_normalizing_file_contents():
    assert call_key("read_file", {"path": "./x"}) == call_key(
        "read_file", {"max_lines": 500, "start_line": 1, "path": "x"}
    )
    assert call_key("shell", {"command": "cat    'x'"}) == call_key("shell", {"command": "cat x"})
    for name, field, a, b in [
        ("read_file", "start_line", 1, 2),
        ("search_files", "pattern", "a b", "a  b"),
        ("write_file", "content", "a", "a "),
    ]:
        assert call_key(name, {field: a}) != call_key(name, {field: b})


def test_window_is_bounded_and_does_not_save_data():
    state = None
    for index in range(3 * WINDOW):
        state = observe(
            state,
            1,
            "search_files",
            {"path": "private-dir", "pattern": f"private-{index}"},
            {"success": True, "output": {"matches": [f"private-secret-{index}"]}},
            NOW,
        )
    assert len(state["window"]) == WINDOW
    assert "private" not in json.dumps(state)
    public = public_progress(state, 1, "running", NOW)
    assert public["actions"] == 3 * WINDOW and public["repeats"] == 0
    assert "window" not in public and len(json.dumps(public, default=str)) < 350


def test_distinct_errors_without_evidence_are_also_bounded():
    state = None
    for index in range(6):
        state = observe(
            state,
            1,
            "shell",
            {"command": f"cmd {index}"},
            {"success": True, "output": {"exit_code": 2}},
            NOW,
        )
        if index == 3:
            assert state["state"] == "warning"
    assert state["state"] == "blocked" and state["reason"] == "no_progress"
    assert state["errors"] == 6 and state["evidence"] is None


def test_repair_attempts_do_not_hide_same_failure_but_new_diagnostics_and_pass_count():
    state = None
    for index in range(5):
        state = observe(
            state,
            1,
            "edit_file",
            {"path": "x", "new_text": str(index)},
            {"success": True, "output": {"replacements": 1}},
            NOW,
        )
        assert state["evidence"] == "mutation"
        before = state
        state = observe(
            state,
            1,
            "run_checks",
            {"kind": "test"},
            {
                "success": True,
                "output": {"results": [{"exit_code": 1, "stdout": f"FAILED test_x in 0.{index}s"}]},
            },
            NOW,
        )
        if index == 2:
            assert state["state"] == "warning"
    assert state["state"] == "blocked" and state["reason"] == "failed_check"
    for code, expected in ((1, "check_failed"), (0, "check_passed")):
        changed = observe(
            before,
            1,
            "run_checks",
            {"kind": "test"},
            {"success": True, "output": {"results": [{"exit_code": code, "stdout": "new"}]}},
            NOW,
        )
        assert changed["state"] == "normal" and changed["evidence"] == expected


def test_alternating_repeat_and_empty_ranges_do_not_count_as_new_data():
    state = None
    for i in range(6):
        line = i + 10
        state = observe(
            state,
            1,
            "read_file",
            {"path": str(i % 2), "start_line": line},
            {
                "success": True,
                "output": {
                    "path": str(i % 2),
                    "start_line": line,
                    "end_line": line - 1,
                    "total_lines": 1,
                    "content": "",
                },
            },
            NOW,
        )
    assert state["state"] == "blocked" and state["stagnant_actions"] == 4


def test_failed_commands_with_edits_and_variable_duration_have_a_limit():
    state = None
    for index in range(5):
        state = observe(state, 1, "file", {"changes": [index]}, {"success": True}, NOW)
        state = observe(
            state,
            1,
            "command",
            {"command": "pytest"},
            {"success": False, "output": f"1 failed in 0.{index}s"},
            NOW,
        )
    assert state["state"] == "blocked" and state["reason"] == "repeated_error"


def test_alternating_failures_have_a_limit_and_passing_resets_it():
    def check(previous, exit_code, text):
        return observe(
            previous,
            1,
            "run_checks",
            {"kind": "test"},
            {"success": True, "output": {"results": [{"exit_code": exit_code, "stdout": text}]}},
            NOW,
        )

    state = None
    for index in range(8):
        state = check(state, 1, str(index % 2))
        assert state["state"] != "blocked"
        state = observe(state, 1, "edit_file", {"new_text": str(index)}, {"success": True}, NOW)
    assert check(state, 1, "0")["state"] == "blocked"
    passed = check(state, 0, "passed")
    assert check(passed, 1, "0")["state"] == "normal"
