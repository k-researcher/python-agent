from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent.api import settings, supervisor
from agent.llm import LLMResponse
from tests.integration.helpers import authed_client
from tests.integration.test_reasoning_retry import reasoning_models
from tests.integration.test_session_deletion import seed_project, seed_session
from tests.integration.test_settings_api import client

__all__ = ["reasoning_models", "client"]


def wait_for_reply(client: TestClient, url: str) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        session: dict[str, Any] = client.get(url).json()
        if session["status"] == "completed":
            return session
        time.sleep(0.02)
    pytest.fail(f"Ответ не завершён: {session['status']}")


@pytest.mark.usefixtures("reasoning_models")
def test_switch_during_running_model_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from threading import Event

    from tests.integration.test_autonomy import Scenario

    calls: list[tuple[str, set[str], Any]] = []
    started, resume = Event(), Event()
    scenario = Scenario(("list_dir", {"path": "."}))

    class Reader:
        endpoint = "https://fake.example/v1/chat/completions"

        async def chat(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **options: Any
        ) -> LLMResponse:
            names = {tool["function"]["name"] for tool in tools}
            calls.append((messages[0]["content"], names, options["reasoning_effort"]))
            if len(calls) == 1:
                started.set()
                assert await asyncio.to_thread(resume.wait, 10)
            return await scenario.chat()

    monkeypatch.setattr(supervisor, "llm", Reader())
    with authed_client() as client:
        project = client.post(
            "/api/projects", json={"name": "Test", "root_path": str(tmp_path)}
        ).json()
        session = client.post(
            "/api/sessions",
            json={
                "project_id": project["id"],
                "prompt": "Первый",
                "mode": "dev",
                "reasoning_effort": "high",
            },
        ).json()
        url = f"/api/sessions/{session['id']}"
        try:
            assert started.wait(5)
            initial = client.get(url).json()
            assert initial["status"] == "running"
            for invalid in [
                {"mode": "unknown"},
                {"mode": "ask", "reasoning_effort": "unknown"},
                {},
            ]:
                assert client.patch(url + "/preferences", json=invalid).status_code == 422
                assert "pending_mode" not in client.get(url).json()["configuration"]
            response = client.patch(
                url + "/preferences", json={"mode": "arch", "reasoning_effort": "low"}
            )
            assert response.status_code == 200, response.text
            state = response.json()
            assert state["configuration"]["pending_mode"] == "arch"
            assert state["mode"] == "dev"
            assert state["configuration"]["reasoning_effort"] == "low"
        finally:
            resume.set()
        result = wait_for_reply(client, url)
        assert result["mode"] == "arch"
        assert result["run_generation"] == initial["run_generation"]
        assert "pending_mode" not in result["configuration"]
        assert result["configuration"]["budget"] == initial["configuration"]["budget"]
        assert calls[0][2] == "high" and "write_file" in calls[0][1]
        assert (settings.prompts_dir / "arch.md").read_text().strip() in calls[1][0]
        assert calls[1][2] == "low" and "write_file" not in calls[1][1]
        assert (
            client.patch(
                url + "/preferences", json={"mode": "dev", "reasoning_effort": "auto"}
            ).status_code
            == 200
        )
        assert client.get(url).json()["configuration"]["reasoning_effort"] == "auto"
        assert (
            client.post(
                url + "/messages", json={"content": "Второй", "reasoning_effort": "high"}
            ).status_code
            == 201
        )
        assert wait_for_reply(client, url)["configuration"]["reasoning_effort"] == "auto"
        assert "write_file" in calls[-1][1] and calls[-1][2] == "high"
        rows = client.get(url + "/messages").json()
        assert [r["content"] for r in rows if r["role"] == "user"] == ["Первый", "Второй"]


@pytest.mark.parametrize(
    ("scope", "expected"), [("workspace", 403), ("child", 409), ("noroot", 409)]
)
def test_preference_denial_keeps_chat_unchanged(
    client: TestClient, tmp_path: Path, scope: str, expected: int
) -> None:
    project_id = seed_project(client, tmp_path / "sample", workspace=scope == "workspace")
    parent = seed_session(client, project_id) if scope == "child" else None
    status = "running" if scope == "running" else "completed"
    sid = seed_session(client, project_id, status, parent)
    url = f"/api/sessions/{sid}"
    before = client.get(url).json()
    response = client.patch(url + "/preferences", json={"mode": "arch", "reasoning_effort": "auto"})
    assert response.status_code == expected, response.text
    after = client.get(url).json()
    for key in ["mode", "configuration", "run_generation", "status"]:
        assert after[key] == before[key]
