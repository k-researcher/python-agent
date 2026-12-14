import json
from pathlib import Path

import pytest

from agent.api import supervisor
from agent.llm import LLMResponse
from tests.integration.helpers import authed_client
from tests.integration.test_api import wait_for_status


class Scenario:
    endpoint = "https://fake.example"

    def __init__(self, *calls):
        self.calls = iter(calls)

    async def chat(self, *args, **kwargs):
        call = next(self.calls, None)
        if not call:
            return LLMResponse("Done", [], "stop", 5, 1)
        name, arguments = call
        return LLMResponse(
            None,
            [
                {
                    "id": "tool-" + name,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
            "tool_calls",
            5,
            2,
        )


def project(client, tmp_path):
    result = client.post("/api/projects", json={"name": "Example", "root_path": str(tmp_path)})
    assert result.status_code == 201, result.text
    pid = result.json()["id"]
    return pid, "/api/projects/" + pid + "/autonomy"


def start(client, pid):
    response = client.post(
        "/api/sessions", json={"project_id": pid, "prompt": "Example", "mode": "dev"}
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_edit_inside_project_without_confirmation(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        supervisor,
        "llm",
        Scenario(
            ("write_file", {"path": "src/report.py", "content": "value = 1"}),
            ("edit_file", {"path": "src/report.py", "old_text": "1", "new_text": "2"}),
            ("read_file", {"path": "src/report.py"}),
        ),
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        assert client.get(url).json()["enabled"] is False
        assert client.put(url, json={"enabled": True}).status_code == 200
        assert client.put(url, json={"enabled": False}).status_code == 409
        assert client.put(url, json={"enabled": True, "push": "allow"}).status_code == 422
        sid = start(client, pid)
        wait_for_status(client, sid, "completed")
        assert client.get(f"/api/sessions/{sid}/approvals").json() == []
        assert (tmp_path / "src/report.py").read_text() == "value = 2"


@pytest.mark.parametrize(
    "command", ["git commit -m msg", "git -C . push", "/usr/bin/git push --force"]
)
def test_publication_blocked_before_approval(tmp_path, monkeypatch, command):
    monkeypatch.setattr(supervisor, "llm", Scenario(("shell", {"command": command})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "completed")
        assert "Запрещено" in client.get(f"/api/sessions/{sid}/messages").text


def test_change_cancels_pending_action(tmp_path, monkeypatch):
    file = tmp_path / "report.txt"
    file.write_text("old")
    monkeypatch.setattr(
        supervisor, "llm", Scenario(("write_file", {"path": "report.txt", "content": "new"}))
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        saved = client.put(url, json={"enabled": True}).json()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        approval = client.get(f"/api/sessions/{sid}/approvals").json()[0]
        client.put(url, json={**saved, "overwrite": "deny"}).raise_for_status()
        client.post(
            "/api/approvals/" + approval["id"], json={"decision": "approve"}
        ).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert file.read_text() == "old"


def test_stop_only_this_project(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "llm", Scenario(("shell", {"command": "rm -rf sample"})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        assert client.post(url + "/stop").json() == {"requested": 1}
        wait_for_status(client, sid, "stopped")


def test_history_does_not_disclose_content_or_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(
        supervisor, "llm", Scenario(("write_file", {"path": "private.txt", "content": "marker"}))
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        wait_for_status(client, start(client, pid), "completed")
        history = client.get(url + "/history")
        assert history.json()[0]["decision"] == "allow"
        assert "marker" not in history.text and "private.txt" not in history.text
        assert client.get(url, headers={"X-Agent-Token": "invalid"}).status_code == 401


def test_reviewed_deletion_requires_owner_and_only_applies_once(tmp_path, monkeypatch):
    file = tmp_path / "demo.txt"
    file.write_text("x")
    monkeypatch.setattr(supervisor, "llm", Scenario(("remove_file", {"path": "demo.txt"})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        assert file.exists()
        aid = client.get(f"/api/sessions/{sid}/approvals").json()[0]["id"]
        client.post("/api/approvals/" + aid, json={"decision": "approve"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert not file.exists()
        assert client.post("/api/approvals/" + aid, json={"decision": "approve"}).status_code == 409
