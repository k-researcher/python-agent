"""Exercise the real session API, run_agent dispatch and durable generation fences."""

import asyncio
import json
from collections import Counter

import pytest
from sqlalchemy import select, update

from agent.api import settings, supervisor
from agent.config import LLMProfileSettings, Settings
from agent.database import session_factory
from agent.llm import LLMResponse
from agent.models import Session, SessionRunOutcome
from agent.run_admission import RunAdmission
from agent.run_finish import finish_run
from agent.runtime import AgentSupervisor
from agent.session_fence import CURRENT_FENCE
from tests.integration.helpers import authed_client
from tests.integration.test_api import wait_for_status
from tests.integration.test_autonomy import project
from tests.integration.test_parallel_tools import _call
from tests.integration.test_runtime_start import make_session


def configure(monkeypatch, cap, profiles):
    monkeypatch.setattr(settings, "max_parallel_sessions", cap)
    monkeypatch.setattr(settings, "default_llm_profile", "lead")
    monkeypatch.setattr(
        settings,
        "llm_profiles",
        {
            name: LLMProfileSettings(base_url="https://model.invalid/v1", model=name)
            for name in profiles
        },
    )
    monkeypatch.setattr(
        supervisor, "_admission", RunAdmission(cap, settings.profile_parallel_limits)
    )
    monkeypatch.setattr(supervisor, "_semaphore", asyncio.Semaphore(cap))
    monkeypatch.setattr(supervisor, "_llm_clients", profiles)
    monkeypatch.setattr(supervisor, "llm", profiles["lead"])
    monkeypatch.setattr(supervisor, "_last_models", None)


def spawn(client, tmp_path):
    pid, rules = project(client, tmp_path)
    client.put(rules, json={"enabled": True, "child": "allow"}).raise_for_status()
    response = client.post(
        "/api/sessions",
        json={
            "project_id": pid,
            "prompt": "launch",
            "mode": "dev",
            "llm_profile": "lead",
            "budget": {"max_steps": 4},
        },
    )
    response.raise_for_status()
    return response.json()["id"]


def test_real_background_fanout_five_on_each_profile_then_sixth(tmp_path, monkeypatch):
    active = Counter()
    entered = asyncio.Queue()
    release = asyncio.Event()
    first = asyncio.Event()
    profiles = ["deepseek"] * 6 + ["qwen4"] * 5

    class Client:
        endpoint = "https://model.invalid/v1/chat/completions"

        def __init__(self, name):
            self.name = name

        async def chat(self, messages, tools, **kwargs):
            if self.name == "lead":
                if not any(m["role"] == "tool" for m in messages):
                    calls = [
                        _call(
                            i,
                            "run_agent",
                            {
                                "mode": "ask",
                                "wait": False,
                                "llm_profile": p,
                                "prompt": f"read-{i}",
                            },
                        )
                        for i, p in enumerate(profiles)
                    ]
                    return LLMResponse(None, calls, "tool_calls", 3, 1)
            else:
                assert "write_file" not in {t["function"]["name"] for t in tools}
                active[self.name] += 1
                entered.put_nowait((self.name, active.copy()))
                try:
                    if self.name == "deepseek" and active[self.name] == 1:
                        await first.wait()
                    else:
                        await release.wait()
                finally:
                    active[self.name] -= 1
            return LLMResponse("done", [], "stop", 3, 1)

    async def next_entry():
        return await asyncio.wait_for(entered.get(), 10)

    configure(monkeypatch, 10, {name: Client(name) for name in {"lead", *profiles}})
    with authed_client() as client:
        sid = spawn(client, tmp_path)
        try:
            arrivals = [client.portal.call(next_entry) for _ in range(10)]
            assert Counter(p for p, _ in arrivals) == {"deepseek": 5, "qwen4": 5}
            assert arrivals[-1][1] == {"deepseek": 5, "qwen4": 5}
            children = client.get(f"/api/sessions/{sid}/children").json()
            assert len(children) == 11
            assert all(row["budget"]["max_steps"] == 4 for row in children)
            assert sum(row["status"] == "pending" for row in children) == 1
            snapshot = client.get("/api/monitor/admission").json()
            assert snapshot["global_limit"] == snapshot["active"] == 10
            assert snapshot["queued"] == 1
            for name, queued in [("deepseek", 1), ("qwen4", 0)]:
                assert snapshot["profiles"][name] == {
                    "limit": 5,
                    "effective_limit": 5,
                    "active": 5,
                    "queued": queued,
                }
            client.portal.call(first.set)
            assert client.portal.call(next_entry) == ("deepseek", {"deepseek": 5, "qwen4": 5})
            assert client.get("/api/monitor/admission").json()["queued"] == 0
        finally:
            client.portal.call(release.set)
            client.portal.call(first.set)
        for row in children:
            wait_for_status(client, row["id"], "completed", timeout=10)
        assert not list(tmp_path.iterdir())


def test_nested_wait_returns_all_permits_at_cap_one(tmp_path, monkeypatch):
    order = []

    class Client:
        endpoint = "https://model.invalid/v1/chat/completions"

        async def chat(self, messages, tools, **kwargs):
            prompt = next(m["content"] for m in messages if m["role"] == "user")
            order.append(prompt)
            snapshot = supervisor._admission.snapshot(["lead"])
            assert snapshot.active == snapshot.profiles["lead"].active == 1
            assert snapshot.queued == 0
            if messages[-1]["role"] == "tool":
                assert json.loads(messages[-1]["content"])["output"]["status"] == "completed"
            elif prompt != "leaf":
                call = _call(
                    1,
                    "run_agent",
                    {
                        "mode": "dev",
                        "wait": True,
                        "prompt": "middle" if prompt == "launch" else "leaf",
                    },
                )
                return LLMResponse(None, [call], "tool_calls", 1, 1)
            return LLMResponse("done", [], "stop", 1, 1)

    configure(monkeypatch, 1, {"lead": Client()})
    with authed_client() as client:
        sid = spawn(client, tmp_path)
        wait_for_status(client, sid, "completed", timeout=8)
        assert order == ["launch", "middle", "leaf", "middle", "launch"]


async def test_duplicate_jobs_cancel_failure_and_recovery(tmp_path, monkeypatch):
    worker = AgentSupervisor(Settings(max_parallel_sessions=1))
    parent = await make_session(tmp_path)
    ids = [await make_session(tmp_path, parent_id=parent, run_generation=1) for _ in range(3)]
    entered = asyncio.Event()
    calls = []

    async def run(sid):
        fence = CURRENT_FENCE.get()
        calls.append((sid, fence.generation))
        if sid == ids[0] and not entered.is_set():
            entered.set()
            await asyncio.Event().wait()
        if sid == ids[1] and fence.generation == 1:
            raise RuntimeError("synthetic failure")
        async with session_factory() as db:
            await finish_run(db, sid, fence.generation, "completed")
            await db.commit()

    monkeypatch.setattr(worker, "_run", run)
    async with asyncio.timeout(8):
        blocked = asyncio.create_task(worker.run_job(ids[0], 1))
        await entered.wait()
        stale = asyncio.create_task(worker.run_job(ids[2], 1))
        while not worker._admission._queue:
            await asyncio.sleep(0)
        async with session_factory() as db:
            await db.execute(
                update(Session)
                .where(Session.id == ids[2])
                .values(run_generation=2, owner_token=None, lease_until=None)
            )
            await db.commit()
        blocked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await blocked
        await stale
        await asyncio.gather(worker.run_job(ids[1], 1), worker.run_job(ids[1], 1))
        async with session_factory() as db:
            assert (await db.get(SessionRunOutcome, (ids[1], 1))).status == "error"
            assert all(row.owner_token is None for row in await db.scalars(select(Session)))
            await db.execute(
                update(Session)
                .where(Session.id == ids[1])
                .values(status="pending", run_generation=2)
            )
            await db.commit()
        restarted = AgentSupervisor(worker.settings)
        monkeypatch.setattr(restarted, "_run", run)
        await restarted.reconcile_pending()
        await asyncio.gather(*restarted._tasks.values())
        assert Counter(calls) == Counter(
            [(ids[0], 1), (ids[0], 1), (ids[1], 1), (ids[1], 2), (ids[2], 2)]
        )
        assert not worker._admission._active and not restarted._admission._active


def test_background_writers_take_turns_in_shared_project(tmp_path, monkeypatch):
    from agent.tools.builtin import WriteFileTool

    first = asyncio.Event()
    release = asyncio.Event()
    writes = []
    original = WriteFileTool.execute

    async def write(tool, context, arguments):
        writes.append(arguments["path"])
        if len(writes) == 1:
            first.set()
            await release.wait()
        return await original(tool, context, arguments)

    class Client:
        endpoint = "https://model.invalid/v1/chat/completions"

        async def chat(self, messages, tools, **kwargs):
            prompt = next(m["content"] for m in messages if m["role"] == "user")
            if any(m["role"] == "tool" for m in messages):
                return LLMResponse("done", [], "stop", 2, 1)
            if prompt == "launch":
                calls = [
                    _call(i, "run_agent", {"mode": "dev", "wait": False, "prompt": name})
                    for i, name in enumerate(["one", "two"])
                ]
            else:
                calls = [_call(1, "write_file", {"path": prompt, "content": prompt})]
            return LLMResponse(None, calls, "tool_calls", 2, 1)

    async def queued():
        async with asyncio.timeout(6):
            await first.wait()
            while not supervisor._admission._queue:
                await asyncio.sleep(0)

    monkeypatch.setattr(WriteFileTool, "execute", write)
    configure(monkeypatch, 5, {"lead": Client()})
    with authed_client() as client:
        sid = spawn(client, tmp_path)
        try:
            client.portal.call(queued)
            assert len(writes) == 1
            assert not list(tmp_path.iterdir())
        finally:
            client.portal.call(release.set)
        children = client.get(f"/api/sessions/{sid}/children").json()
        assert len(children) == 2
        for child in children:
            wait_for_status(client, child["id"], "completed", timeout=6)
        assert sorted(writes) == ["one", "two"]
        assert sorted(path.read_text() for path in tmp_path.iterdir()) == ["one", "two"]


async def test_approved_waited_child_needs_no_second_redis_consumer(tmp_path):
    from agent.models import Approval, Project
    from agent.session_service import create_session_record
    from tests.integration.test_autonomy import Scenario
    from tests.integration.test_runtime_start import fake_queue

    worker = AgentSupervisor(Settings(max_parallel_sessions=1))
    worker.task_queue = fake_queue("waited-resume")
    worker.llm = Scenario(("write_file", {"path": "post", "content": "approved"}))
    async with session_factory() as db:
        project_row = Project(name="test", root_path=str(tmp_path))
        db.add(project_row)
        await db.flush()
        parent = await create_session_record(db, worker.settings, project_row, "parent", "dev")

    async def wait():
        async with worker._admission.run("default", tmp_path, child=False, writer=True):
            return await worker._spawn_child(parent, "dev", "write", True, None)

    async with asyncio.timeout(8):
        task = asyncio.create_task(wait())
        try:
            while True:
                async with session_factory() as db:
                    approval_id = await db.scalar(select(Approval.id))
                if approval_id:
                    break
                await asyncio.sleep(0.01)
            assert not (tmp_path / "post").exists()
            await worker.resolve_approval(approval_id, "approve", None)
            result = await task
            assert result["status"] == "completed" and result["response"] == "Done"
            assert (tmp_path / "post").read_text() == "approved"
            # Late delivery of the already completed continuation is inert.
            queued = await worker.task_queue.read("late", count=1, block_ms=1)
            assert queued[0].session_id == result["session_id"]
            await worker.run_job(queued[0].session_id, queued[0].generation)
            async with session_factory() as db:
                outcomes = list(await db.scalars(select(SessionRunOutcome)))
                assert len(outcomes) == 1 and outcomes[0].status == "completed"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await worker.shutdown()


def test_saturated_profiles_recover_in_eligible_order(tmp_path, monkeypatch):
    """Drive admission via HTTP. Only model replies and the inference clock are synthetic."""
    import time

    from agent import runtime
    from agent.inference_guard import CURRENT_GUARD, GuardContext
    from agent.llm import LLMError
    from tests.unit.test_inference_guard_deadline import Clock

    entered = asyncio.Queue()
    drain = asyncio.Event()
    request_edit = asyncio.Event()
    fail = asyncio.Event()
    expire = asyncio.Event()
    cancelled = set()

    class Provider:
        endpoint = "https://model.invalid/v1/chat/completions"

        def __init__(self, profile):
            self.profile = profile

        async def chat(self, messages, tools, **kwargs):
            prompt = next(m["content"] for m in messages if m["role"] == "user")
            if messages[-1]["role"] == "tool":
                if prompt == "parent":
                    assert json.loads(messages[-1]["content"])["output"]["status"] == "completed"
                return LLMResponse("done", [], "stop", 2, 1)
            if prompt == "launch":
                # Background readers leave room at the root semaphore for queued requests.
                calls = [
                    _call(
                        i,
                        "run_agent",
                        {
                            "mode": "ask",
                            "wait": False,
                            "prompt": f"d{i}",
                            "llm_profile": "deepseek",
                        },
                    )
                    for i in range(4)
                ]
                return LLMResponse(None, calls, "tool_calls", 2, 1)
            if prompt == "parent":
                call = _call(1, "run_agent", {"mode": "dev", "wait": True, "prompt": "child"})
                return LLMResponse(None, [call], "tool_calls", 2, 1)

            entered.put_nowait((self.profile, prompt))
            try:
                if prompt == "child":
                    await request_edit.wait()
                    call = _call(1, "write_file", {"path": "result", "content": "approved"})
                    return LLMResponse(None, [call], "tool_calls", 2, 1)
                if prompt == "failure":
                    await fail.wait()
                    raise LLMError("synthetic failure")
                if prompt == "timeout":
                    await expire.wait()
                    guard = CURRENT_GUARD.get()
                    guard.clock.advance(guard.deadline)
                await drain.wait()
            except asyncio.CancelledError:
                cancelled.add(prompt)
                raise
            return LLMResponse("done", [], "stop", 2, 1)

    async def next_entry():
        return await asyncio.wait_for(entered.get(), 6)

    def start(pid, profile, prompt, mode="ask"):
        response = client.post(
            "/api/sessions",
            json={
                "project_id": pid,
                "prompt": prompt,
                "mode": mode,
                "llm_profile": profile,
            },
        )
        response.raise_for_status()
        return response.json()["id"]

    def expect_queue(deep, qwen, *, active_each=5):
        deadline = time.monotonic() + 6
        while True:
            stats = client.get("/api/monitor/admission").json()
            assert stats["global_limit"] == 10
            if stats["active"] == 2 * active_each and stats["queued"] == deep + qwen:
                for name, queued in (("deepseek", deep), ("qwen4", qwen)):
                    row = stats["profiles"][name]
                    assert row["effective_limit"] == 5
                    assert (row["active"], row["queued"]) == (active_each, queued)
                return
            assert time.monotonic() < deadline, stats
            time.sleep(0.01)

    limits = {"deepseek": 5, "qwen4": 5}
    monkeypatch.setattr(settings, "profile_parallel_limits", limits)
    monkeypatch.setattr(
        runtime, "GuardContext", lambda m, **kw: GuardContext(m, clock=Clock(), **kw)
    )
    configure(monkeypatch, 10, {p: Provider(p) for p in ["lead", *limits]})
    readers, writer = tmp_path / "readers", tmp_path / "writer"
    readers.mkdir()
    writer.mkdir()
    with authed_client() as client:
        try:
            lead = spawn(client, readers)
            wait_for_status(client, lead, "completed", timeout=6)
            children = client.get(f"/api/sessions/{lead}/children").json()
            pid = children[0]["project_id"]
            roots = [start(pid, "qwen4", f"q{i}") for i in range(5)]
            assert {client.portal.call(next_entry) for _ in range(9)} == {
                *(("deepseek", f"d{i}") for i in range(4)),
                *(("qwen4", f"q{i}") for i in range(5)),
            }
            project_id, rules = project(client, writer)
            client.put(
                rules, json={"enabled": True, "child": "allow", "edit": "ask"}
            ).raise_for_status()
            parent = start(project_id, "deepseek", "parent", mode="dev")
            assert client.portal.call(next_entry) == ("deepseek", "child")
            (child_row,) = client.get(f"/api/sessions/{parent}/children").json()
            child = child_row["id"]
            expect_queue(0, 0)

            # Establish arrival order at admission, independent of SQLite scheduling.
            failed = start(pid, "deepseek", "failure")
            expect_queue(1, 0)
            timed = start(pid, "deepseek", "timeout")
            expect_queue(2, 0)
            replacement = start(pid, "qwen4", "replacement")
            expect_queue(2, 1)
            client.post(f"/api/sessions/{roots[0]}/stop").raise_for_status()
            assert client.portal.call(next_entry) == ("qwen4", "replacement")
            wait_for_status(client, roots[0], "stopped")
            expect_queue(2, 0)

            client.portal.call(request_edit.set)
            assert client.portal.call(next_entry) == ("deepseek", "failure")
            wait_for_status(client, child, "awaiting_confirmation")
            expect_queue(1, 0)
            assert client.get(f"/api/sessions/{parent}").json()["status"] == "running"
            assert not (writer / "result").exists()
            (approval,) = client.get(f"/api/sessions/{child}/approvals").json()
            assert approval["tool_name"] == "write_file"
            client.post(
                f"/api/approvals/{approval['id']}", json={"decision": "approve"}
            ).raise_for_status()
            expect_queue(2, 0)
            client.portal.call(fail.set)
            assert client.portal.call(next_entry) == ("deepseek", "timeout")
            wait_for_status(client, failed, "error")
            assert client.get(f"/api/sessions/{failed}").json()["error"] == "synthetic failure"
            expect_queue(1, 0)
            assert not (writer / "result").exists()

            client.portal.call(expire.set)
            wait_for_status(client, timed, "error", timeout=6)
            assert (
                client.get(f"/api/sessions/{timed}").json()["error_code"] == "llm_inference_timeout"
            )
            wait_for_status(client, child, "completed", timeout=6)
            wait_for_status(client, parent, "completed", timeout=6)
            resumed = client.get(f"/api/sessions/{child}").json()
            assert resumed["run_generation"] == child_row["run_generation"]
            assert (writer / "result").read_text() == "approved"
            assert cancelled == {"q0", "timeout"}
        finally:
            for event in (drain, request_edit, fail, expire):
                client.portal.call(event.set)
        for sid in [*roots[1:], replacement, *(row["id"] for row in children)]:
            wait_for_status(client, sid, "completed", timeout=8)
        expect_queue(0, 0, active_each=0)
        assert entered.empty()
        assert not list(readers.iterdir())
