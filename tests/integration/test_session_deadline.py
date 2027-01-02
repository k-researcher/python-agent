"""Simulate a suspended host by advancing UTC without advancing the event loop."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from agent import api, runtime
from agent.api import supervisor
from agent.database import session_factory
from agent.models import Session, SessionRunOutcome
from tests.integration.helpers import authed_client
from tests.integration.test_runtime_budget import wait_for
from tests.integration.test_session_budget_api import FakeApproval, _create_project


def wake(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=8)

    monkeypatch.setattr(runtime, "datetime", Clock)
    monkeypatch.setattr(api, "datetime", Clock)


def start(client, tmp_path, mode):
    response = client.post(
        "/api/sessions",
        json={
            "project_id": _create_project(client, tmp_path),
            "prompt": "deadline test",
            "mode": mode,
            "budget": {"deadline_seconds": 3600},
        },
    )
    assert response.status_code == 201
    return response.json()["id"]


def check_stopped(client, sid):
    data = client.get(f"/api/sessions/{sid}").json()
    assert data["status"] == "stopped"
    assert data["budget"]["stop_reason"] == "deadline_exceeded"
    assert data["error"] is None
    rows = client.get("/api/monitor").json()
    assert next(r for r in rows if r["session_id"] == sid)["status"] == "stopped"

    async def outcome():
        async with session_factory() as db:
            row = await db.get(Session, sid)
            assert row.owner_token is None and row.lease_until is None
            run = (
                await db.scalars(
                    select(SessionRunOutcome).where(SessionRunOutcome.session_id == sid)
                )
            ).one()
            assert run.generation == row.run_generation
            assert (run.status, run.reason) == ("stopped", "deadline_exceeded")

    client.portal.call(outcome)


@pytest.mark.parametrize("trigger", ["approve", "reconcile"])
def test_expired_confirmation(tmp_path, monkeypatch, trigger):
    monkeypatch.setattr(supervisor, "llm", FakeApproval())
    with authed_client() as client:
        sid = start(client, tmp_path, "dev")
        wait_for(client, sid, "awaiting_confirmation")
        path = f"/api/sessions/{sid}/approvals"
        approval = client.get(path).json()[0]
        wake(monkeypatch)
        if trigger == "approve":
            result = client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
            assert result.status_code == 409 and "deadline_exceeded" in result.json()["detail"]
        else:
            client.portal.call(supervisor.reconcile_pending)
        check_stopped(client, sid)
        client.portal.call(supervisor.reconcile_pending)
        assert not client.get(path).json()
        assert client.get(path + "?pending_only=false").json()[0]["status"] == "cancelled"
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        assert any(m["role"] == "user" and m["content"] == "deadline test" for m in messages)
        assert sum(m["role"] == "tool" for m in messages) == 1
        assert not (tmp_path / "x.txt").exists()


def test_running_reader_expires_after_sleep(tmp_path, monkeypatch):
    entered, cancelled = asyncio.Event(), asyncio.Event()

    class Reader:
        endpoint = "https://model.invalid/v1"

        async def chat(self, *args, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    async def ready():
        await asyncio.wait_for(entered.wait(), 3)

    monkeypatch.setattr(supervisor, "llm", Reader())
    with authed_client() as client:
        sid = start(client, tmp_path, "ask")
        client.portal.call(ready)
        client.portal.call(supervisor.reconcile_pending)
        assert not cancelled.is_set()
        wake(monkeypatch)
        client.portal.call(supervisor.reconcile_pending)
        check_stopped(client, sid)
        assert cancelled.is_set()
        assert supervisor._tasks[sid].done()
        assert not supervisor._admission._active


async def test_expired_orphan_and_newer_generation(tmp_path, monkeypatch):
    from agent.session_fence import new_generation
    from tests.integration.test_runtime_start import make_session

    worker = runtime.AgentSupervisor(api.settings)
    now = datetime.now(UTC)
    state = {
        "run_generation": 2,
        "started_at": now.isoformat(),
        "limits": {"max_steps": 1, "deadline_seconds": 60},
    }
    orphan = await make_session(
        tmp_path,
        status="running",
        run_generation=2,
        budget_state=state,
        owner_token="expired",
        lease_until=now - timedelta(seconds=1),
    )
    newer = await make_session(tmp_path, status="running", run_generation=2, budget_state=state)
    original_lock = runtime.lock_session

    async def race(db, sid):
        if sid == newer:
            async with session_factory() as other:
                await new_generation(other, newer)
                await other.commit()
        return await original_lock(db, sid)

    monkeypatch.setattr(runtime, "lock_session", race)
    wake(monkeypatch)
    await worker.reconcile_pending()
    await worker.reconcile_pending()
    async with session_factory() as db:
        expired = await db.get(Session, orphan)
        assert expired.status == "stopped" and expired.owner_token is None
        assert expired.lease_until is None
        assert expired.budget_state["stop_reason"] == "deadline_exceeded"
        current = await db.get(Session, newer)
        assert current.run_generation == 3 and current.status == "running"
        assert "stop_reason" not in current.budget_state
        assert await db.get(SessionRunOutcome, (newer, 3)) is None
    assert not worker._tasks


def test_restart_reconciles_waiting_approval_then_allows_new_run(tmp_path, monkeypatch):
    from agent.llm import LLMResponse
    from tests.integration.test_runtime_budget import ScriptedLLM

    monkeypatch.setattr(supervisor, "llm", FakeApproval())
    with authed_client() as client:
        sid = start(client, tmp_path, "dev")
        wait_for(client, sid, "awaiting_confirmation")
        path = f"/api/sessions/{sid}"
        before = client.get(path).json()["run_generation"]

    fresh = ScriptedLLM([LLMResponse("done", [], "stop", 3, 1)])
    monkeypatch.setattr(supervisor, "llm", fresh)
    with monkeypatch.context() as clock:
        wake(clock)
        with authed_client() as client:
            wait_for(client, sid, "stopped")
            check_stopped(client, sid)
            assert not client.get(path + "/approvals").json()
            assert fresh.calls == 0
    with authed_client() as client:
        client.post(path + "/messages", json={"content": "continue"}).raise_for_status()
        wait_for(client, sid, "completed")
        data = client.get(path).json()
        assert data["run_generation"] == before + 1
        assert data["budget"]["stop_reason"] is None
        assert fresh.calls == 1 and not (tmp_path / "x.txt").exists()


def test_user_stop_is_not_replaced_by_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "llm", FakeApproval())
    with authed_client() as client:
        sid = start(client, tmp_path, "dev")
        wait_for(client, sid, "awaiting_confirmation")
        path = f"/api/sessions/{sid}"
        client.post(path + "/stop").raise_for_status()
        wake(monkeypatch)
        client.portal.call(supervisor.reconcile_pending)
        data = client.get(path).json()
        assert data["status"] == "stopped" and data["budget"]["stop_reason"] is None
        assert not (tmp_path / "x.txt").exists()
