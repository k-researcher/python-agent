"""Follow read_file continuations from the actual model-facing tool messages."""

import json

from agent.api import supervisor
from agent.llm import LLMResponse
from agent.tools.builtin import READ_FILE_PAGE_BYTES
from tests.integration.helpers import authed_client
from tests.integration.test_api import wait_for_status
from tests.integration.test_autonomy import project
from tests.integration.test_parallel_tools import _call


def test_ask_reads_identical_fragments_without_loop_stop(tmp_path, monkeypatch):
    path = tmp_path / "view.blade.php"
    source = "я" * 90_000 + " end"
    path.write_text(source)
    received = []

    class Reader:
        endpoint = "https://model.invalid/v1/chat/completions"

        async def chat(self, messages, tools, **kwargs):
            args = {"path": path.name}
            if messages[-1]["role"] == "tool":
                text = messages[-1]["content"]
                assert len(text.encode()) <= READ_FILE_PAGE_BYTES
                result = json.loads(text)
                assert result["success"] and "runtime_notice" not in result
                received.append(text)
                page = result["output"]
                if "next" not in page:
                    return LLMResponse("done", [], "stop", 3, 1)
                args.update(page["next"])
            call = _call(len(received), "read_file", args)
            return LLMResponse(None, [call], "tool_calls", 3, 1)

    monkeypatch.setattr(supervisor, "llm", Reader())
    with authed_client() as client:
        pid, _ = project(client, tmp_path)
        response = client.post(
            "/api/sessions",
            json={
                "project_id": pid,
                "prompt": "Inspect",
                "mode": "ask",
                "budget": {"max_steps": 10},
            },
        )
        response.raise_for_status()
        sid = response.json()["id"]
        wait_for_status(client, sid, "completed", timeout=10)
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        assert [m["content"] for m in messages if m["role"] == "tool"] == received
        pieces = [json.loads(text)["output"]["content"] for text in received]
        assert len(pieces) > 5 and len(set(pieces[:5])) == 1
        assert "".join(pieces) == source
        row = next(r for r in client.get("/api/monitor").json() if r["session_id"] == sid)
        assert row["progress"]["actions"] == len(pieces)
        assert row["progress"]["repeats"] == 0
