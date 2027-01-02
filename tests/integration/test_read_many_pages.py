"""Follow both kinds of read_many continuation through the session API."""

import json

from agent.api import supervisor
from agent.llm import LLMResponse
from tests.integration.helpers import authed_client
from tests.integration.test_api import wait_for_status
from tests.integration.test_autonomy import project
from tests.integration.test_parallel_tools import _call


def test_model_can_finish_preview_and_resume_file_list(tmp_path, monkeypatch):
    paths = ["missing", "large", "last"]
    body = 'я🙂"\\' * 4500 + " end"
    (tmp_path / "large").write_text('password="' + "private_marker" * 3000 + '"\n' + body)
    (tmp_path / "last").write_text("done")
    received = []

    class Reader:
        endpoint = "https://model.invalid/v1/chat/completions"

        async def chat(self, messages, tools, **kwargs):
            if messages[-1]["role"] == "tool":
                text = messages[-1]["content"]
                assert len(text.encode()) <= 30_000 and "private_marker" not in text
                received.append(text)
            if not received:
                call = _call(1, "read_many", {"paths": paths})
            elif len(received) == 1:
                page = json.loads(received[0])["output"]
                assert "error" in page["files"][0] and page["files"][1]["truncated"]
                call = _call(2, "read_file", {"path": paths[1], **page["read_file"]["1"]})
            elif len(received) == 2:
                index = json.loads(received[0])["output"]["next_index"]
                call = _call(3, "read_many", {"paths": paths[index:]})
            else:
                return LLMResponse("done", [], "stop", 3, 1)
            return LLMResponse(None, [call], "tool_calls", 3, 1)

    monkeypatch.setattr(supervisor, "llm", Reader())
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        response = client.post(
            "/api/sessions", json={"project_id": pid, "prompt": "Inspect", "mode": "ask"}
        )
        response.raise_for_status()
        sid = response.json()["id"]
        wait_for_status(client, sid, "completed", timeout=8)
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        assert [m["content"] for m in messages if m["role"] == "tool"] == received
        first, tail, last = [json.loads(message)["output"] for message in received]
        assert first["files"][1]["content"] + tail["content"] == 'password="[REDACTED]"\n' + body
        assert last == {"files": [{"path": "last", "content": "done", "truncated": False}]}
