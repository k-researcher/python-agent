from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from agent.api import settings
from agent.config import LLMProfileSettings
from agent.database import session_factory
from agent.llm import LLMClient, LLMResponse
from agent.models import DEFAULT_WORKSPACE_ID, Project, TeamRoom
from agent.team_runtime import recover_teams
from agent.wire import WireRequest
from tests.integration.helpers import authed_client, login


class Models:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.parallel = threading.Event()
        self.proceed = threading.Event()
        self.proceed.set()
        self.reports = ['{"verdict":"accept","reason":"Совпадает с условием"}']
        self.draft = 0
        self.truncated = False

    async def send(self, client: LLMClient, request: WireRequest) -> LLMResponse:
        assert client.model.max_retries == 0
        assert not request.payload.get("tools")
        context = json.loads(request.payload["messages"][1]["content"])
        model = client.model.model
        self.calls.append((model, context))
        if not context["context"]:
            if len(self.calls) == 2:
                self.parallel.set()
            async with asyncio.timeout(3):
                while not (self.parallel.is_set() and self.proceed.is_set()):
                    await asyncio.sleep(0.005)
            content = "Решение" if model == "a" else "Контрпример"
        elif model == "c":
            content = self.reports.pop(0)
        else:
            self.draft += 1
            content = f"Вариант {self.draft}"
        return LLMResponse(content, [], "length" if self.truncated else "stop", 31, 15, "private")


@pytest.fixture()
def models(monkeypatch: pytest.MonkeyPatch) -> Models:
    fake = Models()

    async def send(client: LLMClient, request: WireRequest) -> LLMResponse:
        return await fake.send(client, request)

    monkeypatch.setattr(settings, "team_enabled", True)
    monkeypatch.setattr(
        settings,
        "llm_profiles",
        {
            name: LLMProfileSettings(
                base_url="https://test.invalid/v1", model=name, api_key="private"
            )
            for name in ("a", "b", "c")
        },
    )
    monkeypatch.setattr(settings, "default_llm_profile", "a")
    monkeypatch.setattr(LLMClient, "send", send)
    return fake


def setup(client: TestClient, path: Path) -> tuple[str, dict[str, Any]]:
    project = client.post("/api/projects", json={"name": "team", "root_path": str(path)})
    assert project.status_code == 201, project.text
    config = client.get("/api/config/public").json()
    return f"/api/projects/{project.json()['id']}/team", {
        "analyst": "a",
        "critic": "c",
        "lead": "b",
        "share": True,
        "goal": "Задача private password=123456",
        "request_id": str(uuid4()),
        "revision": config["models_checksum"],
    }


def finish(client: TestClient, path: str) -> dict[str, Any]:
    room = client.get(path).json()
    for _ in range(15):
        if not room["active"]:
            return room
        room = client.get(path, params={"after": room["version"]}).json()
    raise AssertionError(room)


def test_parallel_and_targeted_revision(models: Models, tmp_path: Path) -> None:
    models.proceed.clear()
    models.reports.insert(0, '{"verdict":"revise","reason":"Нужен пример"}')
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        path = url + "/" + response.json()["id"]
        assert models.parallel.wait(2)
        assert client.post(url, json=body).json()["id"] == response.json()["id"]
        assert client.post(url, json={**body, "goal": "Другое"}).status_code == 409
        other = dict(body, request_id=str(uuid4()))
        assert client.post(url, json=other).status_code == 409
        note = {"text": "Добавь пример", "request_id": str(uuid4())}
        for _ in range(2):
            assert client.post(path + "/notes", json=note).status_code == 200
        models.proceed.set()
        room = finish(client, path)
        assert room["status"] == "completed", room
        assert [m for m, _ in models.calls[2:]] == ["b", "c", "b", "c"]
        events = room["events"]
        assert [e["seq"] for e in events] == list(range(2, room["version"] + 1))
        assert sum(e["kind"] == "note" for e in events) == 1
        assert events[-2]["seq"] in events[-1]["responds_to"]
        assert events[-2]["text"] == "Вариант 2"
        assert {x["kind"] for x in models.calls[2][1]["context"]} == {
            "analysis",
            "challenge",
            "note",
        }
        assert "Вариант 1" not in str(models.calls[-1])
        assert "Нужен пример" in str(models.calls[-2])
        for secret in ("private", "123456"):
            assert secret not in str(room) + str(models.calls)
        assert client.post(path + "/notes", json=note).status_code == 409
        assert client.post(path + "/stop").json()["status"] == "completed"
        assert client.post(url, json=body).json() == room
        assert len(models.calls) == 6


@pytest.mark.parametrize(
    ("verdict", "status", "count"),
    [
        ("accept", "completed", 4),
        ("blocked", "blocked", 4),
        ("revise", "blocked", 6),
        ("yes", "error", 4),
    ],
)
def test_no_unchecked_final(
    models: Models, tmp_path: Path, verdict: str, status: str, count: int
) -> None:
    models.reports = [json.dumps({"verdict": verdict, "reason": "check"})] * 2
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        body["lead"] = "a"
        room = client.post(url, json=body).json()
        result = finish(client, url + "/" + room["id"])
        assert result["status"] == status, result
        assert len(models.calls) == count


def test_stop_and_access(models: Models, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models.proceed.clear()
    monkeypatch.setattr(settings, "api_token", "test-token")
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        path = url + "/" + room["id"]
        assert models.parallel.wait(2)
        assert client.get(path, headers={"X-Agent-Token": "test-token"}).status_code == 404
        original = client.cookies.get("agent_session"), client.headers["X-Agent-CSRF"]
        client.cookies.clear()
        login(client)
        assert client.get(url).json() == []
        assert client.get(path).status_code == 404
        assert client.post(path + "/stop").status_code == 404
        client.cookies.clear()
        client.cookies.set("agent_session", original[0])
        client.headers["X-Agent-CSRF"] = original[1]
        assert client.post(path + "/stop").json()["status"] == "stopped"
        models.proceed.set()
        assert client.post(path + "/stop").json()["status"] == "stopped"
        assert len(models.calls) == 2


def test_recovery_does_not_send_again(models: Models, tmp_path: Path) -> None:
    async def simulate_restart() -> None:
        async with session_factory() as db:
            await db.execute(update(TeamRoom).values(slot=1, status="draft"))
            await db.commit()
        await recover_teams()

    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        path = url + "/" + room["id"]
        assert finish(client, path)["status"] == "completed"
        client.portal.call(simulate_restart)
        assert client.post(url, json=body).json()["status"] == "interrupted"
        assert len(models.calls) == 4


def test_refuse_before_egress(
    models: Models, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def make_shared() -> None:
        async with session_factory() as db:
            await db.execute(update(Project).values(workspace_id=DEFAULT_WORKSPACE_ID))
            await db.commit()

    with authed_client() as client:
        url, body = setup(client, tmp_path)
        for change in ({"share": False}, {"owner": "user"}, {"goal": " "}):
            assert client.post(url, json=body | change).status_code == 422
        for change in ({"lead": "c"}, {"critic": "a"}, {"analyst": "missing"}, {"revision": "old"}):
            assert client.post(url, json=body | change).status_code == 409
        monkeypatch.setattr(settings, "max_session_tokens", 1000)
        assert client.post(url, json=body).status_code == 409
        monkeypatch.setattr(settings, "team_enabled", False)
        assert client.get(url).status_code == 404
        monkeypatch.setattr(settings, "team_enabled", True)
        client.portal.call(make_shared)
        assert client.post(url, json=body).status_code == 404
        assert not models.calls


def test_truncated_answer_is_never_forwarded(models: Models, tmp_path: Path) -> None:
    models.truncated = True
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        assert finish(client, url + "/" + room["id"])["status"] == "error"
        assert len(models.calls) == 2


def test_no_new_call_after_change_of_destination(
    models: Models, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models.proceed.clear()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        assert models.parallel.wait(2)
        other = settings.llm_profiles["b"].model_copy(
            update={"base_url": "https://other.invalid/v1"}
        )
        monkeypatch.setitem(settings.llm_profiles, "b", other)
        models.proceed.set()
        result = finish(client, url + "/" + room["id"])
        assert result["status"] == "error"
        assert len(models.calls) == 2


def test_revoke_during_generation_discards_late_answers(models: Models, tmp_path: Path) -> None:
    from agent.team_runtime import running

    async def check(room_id: str) -> None:
        if room_id in running:
            await running[room_id].task
        async with session_factory() as db:
            room = await db.get(TeamRoom, room_id)
            assert room is not None and not room.events
            assert room.status == "interrupted" and room.slot is None

    models.proceed.clear()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        assert models.parallel.wait(2)
        assert client.post("/auth/logout").is_success
        models.proceed.set()
        client.portal.call(check, room["id"])
        assert len(models.calls) == 2


def test_timeout_is_terminal(
    models: Models, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "max_session_seconds", 0.15)
    models.proceed.clear()
    with authed_client() as client:
        url, body = setup(client, tmp_path)
        room = client.post(url, json=body).json()
        result = finish(client, url + "/" + room["id"])
        assert result["status"] == "error" and not result["active"]
        assert result["events"][-1]["text"] == "Истекло время обсуждения."
        assert len(models.calls) <= 2


def test_strict_review() -> None:
    from agent.team_protocol import TeamError, parse_review

    valid = '{"verdict":"accept","reason":"OK"}'
    assert parse_review(f"```json\n{valid}\n```").verdict == "accept"
    for invalid in (
        valid + valid,
        '{"verdict":"blocked","verdict":"accept","reason":"OK"}',
        '{"verdict":"accept","reason":" "}',
        '{"verdict":"accept","reason":"OK","ignored":"field"}',
        "Ошибка " + valid,
    ):
        with pytest.raises(TeamError):
            parse_review(invalid)
