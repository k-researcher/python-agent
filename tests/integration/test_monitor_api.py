"""The "now working" list: every agent across projects with its step, time and cost."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from agent.database import session_factory
from agent.models import Message, OutboundAudit, Session, SessionStatus, ToolCall, ToolCallStatus
from agent.tool_progress import observe
from tests.integration.helpers import authed_client


def test_admission_counts_permits_without_exposing_private_data(tmp_path, monkeypatch):
    from agent.api import settings, supervisor
    from agent.config import LLMProfileSettings
    from agent.main import app
    from agent.run_admission import RunAdmission

    url = "/api/monitor/admission"
    with TestClient(app) as client:
        assert client.get(url).status_code == 401

    profiles = {
        name: LLMProfileSettings(base_url="https://private.invalid", model="private-model")
        for name in ("first", "second")
    }
    monkeypatch.setattr(settings, "llm_profiles", profiles)
    monkeypatch.setattr(settings, "default_llm_profile", "first")
    pool = RunAdmission(4, {"second": 2, "private-override": 1})
    monkeypatch.setattr(supervisor, "_admission", pool)

    async def use(profile, entered, release):
        async with pool.run(profile, tmp_path, child=True, writer=False):
            entered.set()
            await release.wait()

    async def barrier(event):
        await asyncio.wait_for(event.wait(), 3)

    async def wait_queue(count):
        async with asyncio.timeout(3):
            while pool.snapshot(profiles).queued != count:
                await asyncio.sleep(0)

    with authed_client() as client:
        release = asyncio.Event()
        tasks = []
        try:
            for profile in ("first", "first", "second", None, "first"):
                entered = asyncio.Event()
                tasks.append(client.portal.start_task_soon(use, profile, entered, release))
                if len(tasks) < 5:
                    client.portal.call(barrier, entered)
            client.portal.call(wait_queue, 1)
            response = client.get(url)
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == {
                "global_limit": 4,
                "active": 4,
                "queued": 1,
                "profiles": {
                    "first": {"limit": 5, "effective_limit": 4, "active": 2, "queued": 1},
                    "second": {"limit": 2, "effective_limit": 2, "active": 1, "queued": 0},
                },
            }
            assert not entered.is_set()
            tasks.pop().cancel()
            client.portal.call(wait_queue, 0)
            assert client.get(url).json()["active"] == 4
        finally:
            client.portal.call(release.set)
            for task in tasks:
                task.result(timeout=3)
        assert not entered.is_set()
        idle = client.get(url).json()
        assert idle["active"] == idle["queued"] == 0
        assert all(p["active"] == p["queued"] == 0 for p in idle["profiles"].values())
        monkeypatch.setattr(settings, "execution_mode", "redis")
        remote = client.get(url)
        assert remote.status_code == 200 and remote.json() is None


def _session(client: TestClient, project_id: str, title: str) -> str:
    response = client.post(
        "/api/sessions",
        json={"project_id": project_id, "prompt": title, "mode": "dev", "auto_start": False},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _prepare(working: str, child: str, parent: str) -> None:
    async def apply() -> None:
        async with session_factory() as db:
            row = await db.get(Session, working)
            assert row is not None
            row.status = SessionStatus.running.value
            db.add(
                ToolCall(
                    id="call-monitor",
                    session_id=working,
                    name="write_file",
                    arguments={},
                    risk_level="write",
                    status=ToolCallStatus.running.value,
                )
            )
            db.add(
                OutboundAudit(
                    session_id=working,
                    category="llm",
                    destination="https://llm.example",
                    operation="chat:test",
                    status="completed",
                    prompt_tokens=10,
                    completion_tokens=20,
                    cost_amount="0.03",
                )
            )
            waiting = await db.get(Session, child)
            assert waiting is not None
            waiting.status = SessionStatus.awaiting_confirmation.value
            waiting.parent_id = parent
            await db.commit()

    asyncio.run(apply())


def test_monitor_lists_agents_with_step_project_and_cost(tmp_path: Path) -> None:
    with authed_client() as client:
        project = client.post(
            "/api/projects", json={"name": "Monitor project", "root_path": str(tmp_path)}
        ).json()["id"]
        working = _session(client, project, "Working agent")
        parent = _session(client, project, "Parent agent")
        child = _session(client, project, "Waiting child")
        _prepare(working, child, parent)

        response = client.get("/api/monitor")
        assert response.status_code == 200, response.text
        rows = {row["session_id"]: row for row in response.json()}

        assert rows[working] | {"duration_seconds": 0, "idle_seconds": 0} == {
            "session_id": working,
            "parent_id": None,
            "project_id": project,
            "project": "Monitor project",
            "title": "Working agent",
            "status": "running",
            "model": rows[working]["model"],
            "mode": "dev",
            "action_kind": "tool",
            "action_text": "write_file",
            "duration_seconds": 0,
            "idle_seconds": 0,
            "progress": None,
            "cost": "0.03",
            "has_unknown_cost": False,
        }
        assert rows[child]["status"] == "awaiting_confirmation"
        assert rows[child]["parent_id"] == parent
        order = [row["session_id"] for row in client.get("/api/monitor").json()]
        assert order.index(working) < order.index(child)


def test_monitor_shows_only_public_progress_of_current_run(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)

    async def seed(session_id: str, generation: int) -> None:
        async with session_factory() as db:
            session = await db.get(Session, session_id)
            assert session is not None
            session.run_generation = generation
            # While waiting for approval elapsed time ends at the last observed action.
            session.status = SessionStatus.awaiting_confirmation.value
            state = None
            for index in range(3):
                state = observe(
                    state,
                    1,
                    "read_file",
                    {"path": "private-path"},
                    {"success": True, "output": {"content": "private-result"}},
                    start + timedelta(seconds=index),
                )
            session.tool_progress = state
            db.add(Message(session_id=session_id, role="user", content="private-notice"))
            await db.commit()

    with authed_client() as client:
        project = client.post(
            "/api/projects", json={"name": "Monitor", "root_path": str(tmp_path)}
        ).json()["id"]
        current = _session(client, project, "Current")
        resumed = _session(client, project, "Resumed")
        asyncio.run(seed(current, 1))
        asyncio.run(seed(resumed, 2))
        response = client.get("/api/monitor")
        assert response.status_code == 200, response.text
        assert "private-" not in response.text
        rows = {row["session_id"]: row for row in response.json()}
        assert rows[resumed]["progress"] is None
        assert rows[current]["progress"] == {
            "actions": 3,
            "errors": 0,
            "repeats": 2,
            "stagnant_actions": 2,
            "stagnant_seconds": 2,
            "last_progress_at": "2026-01-01T00:00:00Z",
            "evidence": "read",
            "state": "warning",
            "reason": "repeated_result",
        }


def test_monitor_keeps_agents_from_all_projects_beyond_the_cli_limit(tmp_path: Path) -> None:
    with authed_client() as client:
        for index in range(2):
            (tmp_path / str(index)).mkdir()
        projects = [
            client.post(
                "/api/projects",
                json={
                    "name": f"Project {index}",
                    "root_path": str(tmp_path / str(index)),
                },
            ).json()["id"]
            for index in range(2)
        ]
        ids = {_session(client, projects[index % 2], f"Agent {index}") for index in range(51)}
        response = client.get("/api/monitor")
        assert response.status_code == 200
        assert {row["session_id"] for row in response.json()} == ids
