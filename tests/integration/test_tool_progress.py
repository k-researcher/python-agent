"""Real dispatch, private temporary projects and deterministic model replies."""

import asyncio
import json

import pytest
from sqlalchemy import select

from agent.api import supervisor
from agent.database import session_factory
from agent.engine import DoneEvent, ToolCallEvent, ToolResultEvent
from agent.models import Event, Session, ToolCall
from agent.tool_progress import WARNING
from tests.integration.helpers import authed_client
from tests.integration.test_api import wait_for_status
from tests.integration.test_autonomy import Scenario, project, start
from tests.integration.test_engine_runner import FakeEngine, rows, setup
from tests.integration.test_parallel_tools import FakeToolsLLM, _call
from tests.integration.test_runtime_robustness import InvalidCallsLLM, approve_all

READ = ("read_file", {"path": "private.txt"})
SEARCH = ("search_files", {"pattern": "private-symbol"})


def monitor(client, sid):
    return next(r for r in client.get("/api/monitor").json() if r["session_id"] == sid)


@pytest.mark.parametrize("action", [READ, SEARCH])
def test_repetition_stops_and_new_generation_keeps_history(tmp_path, monkeypatch, action):
    (tmp_path / "private.txt").write_text("private-symbol")
    monkeypatch.setattr(supervisor, "llm", Scenario(*[action] * 10))
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = start(client, pid)
        wait_for_status(client, sid, "stopped")
        url = f"/api/sessions/{sid}"
        assert client.get(url).json()["error_code"] == "repeated_result"
        messages = client.get(url + "/messages").json()
        tools = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        assert len(tools) == 5 and tools[2]["runtime_notice"] == WARNING
        row = monitor(client, sid)
        assert "private" not in json.dumps(row)
        assert row["progress"]["state"] == "blocked"
        assert row["progress"]["repeats"] == 4
        monkeypatch.setattr(supervisor, "llm", Scenario(action))
        client.post(url + "/start").raise_for_status()
        wait_for_status(client, sid, "completed")
        assert monitor(client, sid)["progress"]["actions"] == 1
        assert client.get(url + "/messages").json()[: len(messages)] == messages


def test_read_only_ranges_and_switch_after_warning(tmp_path, monkeypatch):
    (tmp_path / "private.txt").write_text("same\n" * 20)
    ranges = [
        ("read_file", {"path": "private.txt", "max_lines": 1, "start_line": n}) for n in range(1, 9)
    ]
    scenario = Scenario(READ, READ, READ, *ranges)
    seen = []
    original = scenario.chat

    async def chat(messages, *args, **kwargs):
        seen.append(messages)
        return await original(messages, *args, **kwargs)

    monkeypatch.setattr(scenario, "chat", chat)
    monkeypatch.setattr(supervisor, "llm", scenario)
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = client.post(
            "/api/sessions", json={"project_id": pid, "prompt": "Inspect", "mode": "ask"}
        ).json()["id"]
        wait_for_status(client, sid, "completed", timeout=8)
        assert WARNING in seen[3][-1]["content"]
        progress = monitor(client, sid)["progress"]
        assert progress["evidence"] == "read" and progress["actions"] == 11
        assert progress["stagnant_actions"] == 0 and progress["repeats"] == 2


@pytest.mark.parametrize("deny", [False, True])
def test_errors_and_denied_calls_stop_without_granting_permissions(tmp_path, monkeypatch, deny):
    action = ("write_file", {"path": "private.txt", "content": "secret"}) if deny else READ
    monkeypatch.setattr(supervisor, "llm", Scenario(*[action] * 8))
    with authed_client() as client:
        pid, rules = project(client, tmp_path)
        if deny:
            client.put(rules, json={"enabled": True, "edit": "deny"}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "stopped")
        assert client.get(f"/api/sessions/{sid}/approvals").json() == []
        assert not (tmp_path / "private.txt").exists()
        progress = monitor(client, sid)["progress"]
        assert progress["reason"] == "repeated_error"
        assert progress["errors"] == progress["actions"] == 3
        assert progress["last_progress_at"] is None


def test_invalid_calls_reuse_existing_retry_budget_and_report_block(tmp_path, monkeypatch):
    fake = InvalidCallsLLM(8)
    monkeypatch.setattr(supervisor, "llm", fake)
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = start(client, pid)
        wait_for_status(client, sid, "error")
        row = monitor(client, sid)
        assert row["progress"]["reason"] == "invalid_tool_call"
        assert row["progress"]["state"] == "blocked"
        assert row["progress"]["errors"] == fake.calls == 3
        assert not list(tmp_path.iterdir())


def test_approval_preserves_counters_edit_allows_fresh_read(tmp_path, monkeypatch):
    (tmp_path / "private.txt").write_text("first\nsecond")
    read = ("read_file", {"path": "private.txt", "max_lines": 1})
    edit = ("edit_file", {"path": "private.txt", "old_text": "second", "new_text": "other"})
    monkeypatch.setattr(supervisor, "llm", Scenario(read, read, read, edit, read))
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        assert monitor(client, sid)["progress"]["state"] == "warning"
        assert (tmp_path / "private.txt").read_text() == "first\nsecond"
        approve_all(client, sid)
        wait_for_status(client, sid, "completed")
        assert (tmp_path / "private.txt").read_text() == "first\nother"
        progress = monitor(client, sid)["progress"]
        assert progress["actions"] == 5 and progress["stagnant_actions"] == 0


def test_parallel_sessions_and_user_stop(tmp_path, monkeypatch):
    (tmp_path / "private.txt").write_text("old")
    scenario = Scenario(READ, READ, READ, ("write_file", {"path": "private.txt", "content": "new"}))
    original = scenario.chat

    async def chat(messages, *args, **kwargs):
        if any(m.get("content") == "other" for m in messages):
            return await other.chat(messages, *args, **kwargs)
        return await original(messages, *args, **kwargs)

    other = Scenario(READ, READ)
    monkeypatch.setattr(scenario, "chat", chat)
    monkeypatch.setattr(supervisor, "llm", scenario)
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = start(client, pid)
        second = client.post(
            "/api/sessions", json={"project_id": pid, "prompt": "other", "mode": "dev"}
        ).json()["id"]
        wait_for_status(client, sid, "awaiting_confirmation")
        wait_for_status(client, second, "completed")
        assert monitor(client, sid)["progress"]["state"] == "warning"
        assert monitor(client, second)["progress"]["actions"] == 2
        client.post(f"/api/sessions/{sid}/stop").raise_for_status()
        assert monitor(client, sid)["progress"] is None
        assert (tmp_path / "private.txt").read_text() == "old"


def test_batch_bounded_and_no_extra_events(tmp_path, monkeypatch):
    fake = FakeToolsLLM([_call(i, *READ) for i in range(12)])
    monkeypatch.setattr(supervisor, "llm", fake)

    async def inspect(sid):
        async with session_factory() as db:
            session = await db.get(Session, sid)
            assert "private" not in json.dumps(session.tool_progress)
            statuses = list(
                await db.scalars(select(ToolCall.status).where(ToolCall.session_id == sid))
            )
            assert statuses.count("error") == 3 and statuses.count("cancelled") == 9
            events = list(await db.scalars(select(Event).where(Event.session_id == sid)))
            assert sum(e.type == "tool.completed" for e in events) == 3
            assert sum(e.payload.get("reason") == "repeated_error" for e in events) == 1
            assert all("private" not in json.dumps(e.payload) for e in events)

    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        sid = start(client, pid)
        wait_for_status(client, sid, "stopped")
        assert fake.replies == 1
        asyncio.run(inspect(sid))


async def test_native_duplicate_delivery_and_controlled_interrupt(tmp_path, monkeypatch):
    events = []
    for i in range(7):
        item = str(i)
        result = ToolResultEvent(item_id=item, related_item_id=item, output="private", success=True)
        events.extend(
            [
                ToolCallEvent(
                    item_id=item, name="command", input={"command": "cat x"}, status="running"
                ),
                result,
                result,
            ]
        )
    fake = FakeEngine([*events, DoneEvent(status="completed", reason=None)])
    worker, sid = await setup(tmp_path, monkeypatch, fake)
    await worker.run_job(sid, 1)
    session, _, turns, outcomes = await rows(sid)
    assert session.status == "stopped" and session.tool_progress["actions"] == 5
    assert outcomes[0].reason == "repeated_result" and turns[0].state == "done"
    assert fake.interrupts == ["native-turn"] and fake.closed.is_set()


def test_same_failing_check_across_edits_is_blocked(tmp_path, monkeypatch):
    from agent.tools.check_tools import RunChecksTool

    attempts = []

    async def check(self, context, arguments):
        attempts.append(arguments["kind"])
        return {"results": [{"exit_code": 1, "stdout": f"failed in {len(attempts)}s"}]}

    monkeypatch.setattr(RunChecksTool, "execute", check)
    calls = []
    for i in range(6):
        calls.extend(
            [
                ("write_file", {"path": f"file{i}", "content": "new"}),
                ("run_checks", {"kind": "test"}),
            ]
        )
    monkeypatch.setattr(supervisor, "llm", Scenario(*calls))
    with authed_client() as client:
        pid, rules = project(client, tmp_path)
        client.put(rules, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "stopped", timeout=8)
        progress = monitor(client, sid)["progress"]
        assert progress["errors"] == len(attempts) == 5
        assert progress["reason"] == "failed_check" and not (tmp_path / "file5").exists()


def test_loop_cancels_pending_approval_before_it_can_be_used(tmp_path, monkeypatch):
    calls = [_call(1, "write_file", {"path": "must-not-exist", "content": "x"})]
    calls.extend(_call(i, *READ) for i in range(2, 6))
    monkeypatch.setattr(supervisor, "llm", FakeToolsLLM(calls))
    with authed_client() as client:
        pid, rules = project(client, tmp_path)
        client.put(rules, json={"enabled": True, "edit": "ask"}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "stopped")
        assert monitor(client, sid)["progress"]["reason"] == "repeated_error"
        assert client.get(f"/api/sessions/{sid}/approvals").json() == []
        assert not (tmp_path / "must-not-exist").exists()
