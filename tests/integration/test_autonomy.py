import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent import sandbox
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
        rules = client.get(url).json()
        for key, value in rules.items():
            if value in ("ask", "deny", "allow"):
                rules[key] = "allow"
        assert client.put(url, json=rules).status_code == 200
        assert client.get(url).json()["push"] == "allow"
        sid = start(client, pid)
        wait_for_status(client, sid, "completed")
        assert client.get(f"/api/sessions/{sid}/approvals").json() == []
        assert (tmp_path / "src/report.py").read_text() == "value = 2"


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m msg",
        "git -C . push",
        "/usr/bin/git push --force",
        "git merge dev",
        "git rebase dev",
        "git cherry-pick dev",
        "git reset --hard",
        "git clean -fd",
    ],
)
def test_publication_blocked_before_approval(tmp_path, monkeypatch, command):
    monkeypatch.setattr(supervisor, "llm", Scenario(("shell", {"command": command})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(
            url, json={"enabled": True, "commit": "deny", "history": "deny"}
        ).raise_for_status()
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
    (tmp_path / "sample").write_text("x")
    monkeypatch.setattr(supervisor, "llm", Scenario(("remove_file", {"path": "sample"})))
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


def test_changed_file_invalidates_delete(tmp_path, monkeypatch):
    path = tmp_path / "work.txt"
    path.write_text("original")
    monkeypatch.setattr(supervisor, "llm", Scenario(("remove_file", {"path": path.name})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        aid = client.get(f"/api/sessions/{sid}/approvals").json()[0]["id"]
        path.write_text("new work")
        client.post("/api/approvals/" + aid, json={"decision": "approve"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert path.read_text() == "new work"


@pytest.mark.parametrize("alias", ["work.txt", "./work.txt", "absolute"])
def test_rejected_change_does_not_ask_twice(tmp_path, monkeypatch, alias):
    (tmp_path / "work.txt").write_text("original")
    call = ("remove_file", {"path": "work.txt"})
    path = str(tmp_path / "work.txt") if alias == "absolute" else alias
    monkeypatch.setattr(supervisor, "llm", Scenario(call, ("remove_file", {"path": path})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        approvals = f"/api/sessions/{sid}/approvals"
        aid = client.get(approvals).json()[0]["id"]
        client.post("/api/approvals/" + aid, json={"decision": "reject"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert len(client.get(approvals + "?pending_only=false").json()) == 1
        assert (tmp_path / "work.txt").read_text() == "original"


def test_independent_reads_before_approval(tmp_path, monkeypatch):
    from tests.integration.test_parallel_tools import FakeToolsLLM, _call

    (tmp_path / "a").write_text("original")
    (tmp_path / "b").write_text("other")
    monkeypatch.setattr(
        supervisor,
        "llm",
        FakeToolsLLM(
            [
                _call(1, "remove_file", {"path": "a"}),
                _call(2, "read_file", {"path": "b"}),
                _call(3, "read_file", {"path": "a"}),
            ]
        ),
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        results = [item["content"] for item in messages if item["role"] == "tool"]
        assert len(results) == 1 and "other" in results[0]
        aid = client.get(f"/api/sessions/{sid}/approvals").json()[0]["id"]
        client.post("/api/approvals/" + aid, json={"decision": "reject"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        results = [item["content"] for item in messages if item["role"] == "tool"]
        assert len(results) == 3 and "original" in results[-1]


SEARCH = r'grep -rn "bin/\|Scripts/\|npm.cmd\|sys.path" backend/scripts frontend/package.json'
DIAGNOSTIC = ".venv/bin/python -c 'import calc.core as core; print(core.add(2, 3))'"


def sample_project(root: Path) -> None:
    """One wrong function, the test that shows it, and two files for a search by many paths."""
    (root / "calc").mkdir()
    (root / "calc/__init__.py").write_text("")
    (root / "calc/core.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "tests").mkdir()
    (root / "tests/test_core.py").write_text(
        "from calc.core import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    (root / "backend/scripts").mkdir(parents=True)
    (root / "backend/scripts/run_dev.py").write_text(
        "def find_python():\n    return 'bin/python'\n"
    )
    (root / "frontend").mkdir()
    (root / "frontend/package.json").write_text('{"scripts": {"test": "npm.cmd run test"}}\n')


def project_files(root: Path) -> list[str]:
    return sorted(str(item.relative_to(root)) for item in root.rglob("*") if item.is_file())


def tool_results(client, sid: str) -> list[dict]:
    messages = client.get(f"/api/sessions/{sid}/messages").json()
    return [json.loads(item["content"]) for item in messages if item["role"] == "tool"]


def test_read_tools_mask_secrets_before_history_and_model_input(tmp_path, monkeypatch):
    original = "DATABASE_URL = 'postgresql://local:private_marker@db.invalid/test'\n"
    path = tmp_path / "settings.py"
    path.write_text(original)

    class InspectMessages(Scenario):
        seen = 0

        async def chat(self, messages, *args, **kwargs):
            for message in messages:
                if message["role"] == "tool":
                    self.seen += 1
                    assert "private_marker" not in message["content"]
                    assert "[REDACTED]" in message["content"]
            return await super().chat(messages, *args, **kwargs)

    model = InspectMessages(
        ("read_file", {"path": path.name}),
        ("read_many", {"paths": [path.name]}),
        ("search_files", {"pattern": "DATABASE_URL"}),
    )
    monkeypatch.setattr(supervisor, "llm", model)
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "completed")
        results = tool_results(client, sid)
        assert len(results) == 3 and model.seen >= 3
        for result in results:
            assert result["success"] and "[REDACTED]" in str(result)
            assert "private_marker" not in str(result)
        assert client.get(f"/api/sessions/{sid}/approvals?pending_only=false").json() == []
        assert path.read_text() == original


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
def test_development_runs_without_one_confirmation(tmp_path: Path, monkeypatch):
    """Search, diagnosis, an edit and tests pass in one session, with no approval at all."""
    sample_project(tmp_path)
    before = project_files(tmp_path)
    fix = {"path": "calc/core.py", "old_text": "a - b", "new_text": "a + b"}
    monkeypatch.setattr(
        supervisor,
        "llm",
        Scenario(
            ("search_files", {"pattern": "def add"}),
            ("shell", {"command": SEARCH}),
            ("run_checks", {"kind": "test"}),
            ("shell", {"command": DIAGNOSTIC}),
            ("edit_file", fix),
            ("run_checks", {"kind": "test"}),
        ),
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        # The operator names a Python environment outside the project. This test run has one:
        # its own environment, with pytest in it.
        monkeypatch.setattr(
            supervisor.settings, "autonomy_python_envs", {pid: Path(sys.prefix).resolve()}
        )
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "completed", timeout=60)

        approvals = f"/api/sessions/{sid}/approvals?pending_only=false"
        assert client.get(approvals).json() == []
        search, grep, failing, diagnosis, edit, passing = tool_results(client, sid)
        steps = (search, grep, failing, diagnosis, edit, passing)
        assert all(result["success"] for result in steps)

        assert search["output"]["matches"][0]["path"] == "calc/core.py"
        assert grep["output"]["workspace"] == "disposable_copy"
        found = grep["output"]["stdout"]
        assert "run_dev.py" in found and "package.json" in found
        assert failing["output"]["workspace"] == "disposable_copy"
        assert "1 failed" in failing["output"]["results"][0]["stdout"]
        assert diagnosis["output"]["workspace"] == "disposable_copy"
        assert diagnosis["output"]["stdout"].strip() == "-1"
        assert edit["output"] == {"path": "calc/core.py", "replacements": 1}
        assert passing["output"]["workspace"] == "disposable_copy"
        assert "1 passed" in passing["output"]["results"][0]["stdout"]

        assert (tmp_path / "calc/core.py").read_text() == "def add(a, b):\n    return a + b\n"
        # The commands and the tests worked on copies: the project kept its file set.
        assert project_files(tmp_path) == before
        history = client.get(url + "/history").json()
        decisions = [(item["tool"], item["rule"], item["decision"]) for item in reversed(history)]
        assert decisions == [
            ("search_files", "read", "allow"),
            ("shell", "copy", "allow"),
            ("run_checks", "checks", "allow"),
            ("shell", "copy", "allow"),
            ("edit_file", "edit", "allow"),
            ("run_checks", "checks", "allow"),
        ]
        copies = supervisor.settings.data_dir / "sandbox" / sid
        assert not list(copies.glob("check-*"))


def test_terminal_deletion_is_refused_without_approval(tmp_path, monkeypatch):
    """rm never reaches the project: the model is told to use the file tool instead."""
    (tmp_path / "obsolete.txt").write_text("old")
    call = ("shell", {"command": "rm obsolete.txt"})
    monkeypatch.setattr(supervisor, "llm", Scenario(call, call))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "completed")
        approvals = f"/api/sessions/{sid}/approvals?pending_only=false"
        assert client.get(approvals).json() == []
        results = tool_results(client, sid)
        assert len(results) == 2, results
        assert all(not item["success"] and "remove_file" in item["error"] for item in results)
        assert (tmp_path / "obsolete.txt").read_text() == "old"


def test_patch_waiting_for_a_decision_does_not_delay_independent_reads(tmp_path, monkeypatch):
    from tests.integration.test_parallel_tools import FakeToolsLLM, _call

    (tmp_path / "a").write_text("original")
    (tmp_path / "b").write_text("other")
    patch = "--- a/a\n+++ /dev/null\n@@ -1 +0,0 @@\n-original\n"
    monkeypatch.setattr(
        supervisor,
        "llm",
        FakeToolsLLM(
            [
                _call(1, "apply_patch", {"patch": patch}),
                _call(2, "read_file", {"path": "b"}),
                _call(3, "read_file", {"path": "a"}),
            ]
        ),
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        results = tool_results(client, sid)
        # The patch waits for the owner; the read of the untouched file does not.
        assert len(results) == 1 and "other" in json.dumps(results[0])
        aid = client.get(f"/api/sessions/{sid}/approvals").json()[0]["id"]
        client.post("/api/approvals/" + aid, json={"decision": "reject"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert len(tool_results(client, sid)) == 3
        assert (tmp_path / "a").read_text() == "original"


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
def test_copy_command_does_not_delay_independent_reads(tmp_path, monkeypatch):
    """A command that runs in a copy changes nothing in the project and is no reason to wait."""
    from tests.integration.test_parallel_tools import FakeToolsLLM, _call

    (tmp_path / "a").write_text("original")
    (tmp_path / "b").write_text("other word")
    monkeypatch.setattr(
        supervisor,
        "llm",
        FakeToolsLLM(
            [
                _call(1, "remove_file", {"path": "a"}),
                _call(2, "shell", {"command": 'grep -rn "word" b'}),
                _call(3, "read_file", {"path": "b"}),
            ]
        ),
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        results = tool_results(client, sid)
        assert len(results) == 1, results
        assert results[0]["success"] and "other word" in json.dumps(results[0]["output"])
        aid = client.get(f"/api/sessions/{sid}/approvals").json()[0]["id"]
        client.post("/api/approvals/" + aid, json={"decision": "reject"}).raise_for_status()
        wait_for_status(client, sid, "completed")
        results = tool_results(client, sid)
        # The rejected deletion, then the copy command that waited for the decision.
        assert len(results) == 3 and results[-1]["output"]["workspace"] == "disposable_copy"
        assert "other word" in json.dumps(results[-1]["output"])
        assert (tmp_path / "a").read_text() == "original"


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
def test_stop_ends_a_running_copy_command(tmp_path, monkeypatch):
    """Stop ends the command of a running copy, and the copy is removed."""

    def sleeping() -> bool:
        return subprocess.run(["pgrep", "-f", "sleep 4711"], capture_output=True).returncode == 0

    monkeypatch.setattr(supervisor, "llm", Scenario(("shell", {"command": "sleep 4711"})))
    # A copy needs at least one source file.
    (tmp_path / "notes.txt").write_text("x")
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        copies = supervisor.settings.data_dir / "sandbox" / sid
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not sleeping():
            time.sleep(0.02)
        assert sleeping(), "the copy command did not start"
        assert client.post(url + "/stop").json() == {"requested": 1}
        wait_for_status(client, sid, "stopped", timeout=30)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (sleeping() or list(copies.glob("check-*"))):
            time.sleep(0.02)
        assert not list(copies.glob("check-*"))
        assert not sleeping()


@pytest.mark.skipif(not sandbox.available(), reason="macOS sandbox required")
def test_git_index_in_real_repository(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    (tmp_path / "other").write_text("already staged")
    git("add", "other")
    (tmp_path / "selected.py").write_text("print(1)")
    (tmp_path / "scratch").write_text("not selected")
    (tmp_path / ".env").write_text("PRIVATE_MARKER")
    calls = [
        ("shell", {"command": "git status --short"}),
        ("shell", {"command": "git add -- selected.py"}),
        ("shell", {"command": "git diff --cached --stat"}),
        ("shell", {"command": "git restore --staged -- selected.py"}),
        ("git_index", {"action": "stage", "paths": ["selected.py"]}),
        ("shell", {"command": "git diff --cached --check"}),
    ]
    monkeypatch.setattr(supervisor, "llm", Scenario(*calls))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "completed", timeout=40)
        assert not client.get(f"/api/sessions/{sid}/approvals?pending_only=false").json()
        messages = client.get(f"/api/sessions/{sid}/messages").json()
        assert "PRIVATE_MARKER" not in str(messages)
        assert all(r["success"] for r in tool_results(client, sid)), tool_results(client, sid)
        assert git("diff", "--cached", "--name-only").splitlines() == ["other", "selected.py"], str(
            messages
        )[-1800:]
        assert (tmp_path / "selected.py").read_text() == "print(1)"


@pytest.mark.parametrize("change", ["rights", "file"])
def test_git_approval_invalidated(tmp_path, monkeypatch, change):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    path = tmp_path / "file"
    path.write_text("original")
    monkeypatch.setattr(supervisor, "llm", Scenario(("shell", {"command": "git add -- file"})))
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        saved = client.put(url, json={"enabled": True, "git_index": "ask"}).json()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        approval = client.get(f"/api/sessions/{sid}/approvals").json()[0]
        if change == "rights":
            client.put(url, json={**saved, "git_index": "deny"}).raise_for_status()
        else:
            path.write_text("different")
        client.post(
            "/api/approvals/" + approval["id"], json={"decision": "approve"}
        ).raise_for_status()
        wait_for_status(client, sid, "completed")
        assert not subprocess.check_output(["git", "ls-files"], cwd=tmp_path)
        assert not tool_results(client, sid)[0]["success"]


def test_commit_approval_invalidated_when_index_changes(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    path = tmp_path / "report.txt"
    path.write_text("reviewed")
    git("add", "--", "report.txt")
    monkeypatch.setattr(
        supervisor, "llm", Scenario(("shell", {"command": "git commit -m reviewed"}))
    )
    with authed_client() as client:
        pid, url = project(client, tmp_path)
        client.put(url, json={"enabled": True, "commit": "ask"}).raise_for_status()
        sid = start(client, pid)
        wait_for_status(client, sid, "awaiting_confirmation")
        approval = client.get(f"/api/sessions/{sid}/approvals").json()[0]
        path.write_text("changed after review")
        git("add", "--", "report.txt")
        client.post(
            "/api/approvals/" + approval["id"], json={"decision": "approve"}
        ).raise_for_status()
        wait_for_status(client, sid, "completed")
        result = tool_results(client, sid)[0]
        assert not result["success"]
        assert "Изменились права, путь или параметры" in result["error"]
        assert git("show", ":report.txt") == "changed after review"
        assert (
            subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"], cwd=tmp_path, capture_output=True
            ).returncode
            != 0
        )
