"""Admission races use explicit barriers, never provider timing."""

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.config import Settings
from agent.run_admission import RunAdmission


def test_profile_limits_from_environment(monkeypatch):
    monkeypatch.setenv("AGENT_PROFILE_PARALLEL_LIMITS", '{"deepseek":5,"qwen4":2}')
    assert Settings().profile_parallel_limits == {"deepseek": 5, "qwen4": 2}
    for value in [0, -1, 6, True, 1.5]:
        with pytest.raises(ValidationError):
            Settings(profile_parallel_limits={"deepseek": value})


async def test_fifo_cancellation_before_and_after_grant(tmp_path):
    pool = RunAdmission(2, {"a": 1})
    entered = []

    async def use(index):
        async with pool.run("a", tmp_path, child=True, writer=False):
            entered.append(index)

    async with asyncio.timeout(3):
        async with pool.run("a", tmp_path, child=True, writer=False):
            tasks = [asyncio.create_task(use(i)) for i in range(4)]
            await asyncio.sleep(0)
            assert len(pool._queue) == 4
            tasks[1].cancel()
            await asyncio.gather(tasks[1], return_exceptions=True)
            async with pool.run("b", tmp_path, child=True, writer=False):
                assert not entered
        # The first grant is reserved, but the task has not resumed yet.
        tasks[0].cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(item, asyncio.CancelledError) for item in results[:2])
    assert entered == [2, 3] and not pool._active and not pool._queue


async def test_shared_global_limit_and_parked_parent(tmp_path):
    pool = RunAdmission(2, {"a": 1})
    child_entered = asyncio.Event()
    release_child = asyncio.Event()

    async def child():
        async with pool.run("a", tmp_path, child=True, writer=True):
            child_entered.set()
            await release_child.wait()

    async def unrelated():
        async with pool.run("c", tmp_path.with_name("third"), child=True, writer=False):
            return "admitted"

    async with asyncio.timeout(3):
        async with pool.run("a", tmp_path, child=True, writer=True):
            task = asyncio.create_task(child())
            await asyncio.sleep(0)
            assert not child_entered.is_set()
            async with pool.waiting():
                await child_entered.wait()
                async with pool.run("b", tmp_path.parent / "other", child=True, writer=True):
                    third = asyncio.create_task(unrelated())
                    await asyncio.sleep(0)
                    assert len(pool._active) == 2 and len(pool._queue) == 1
                assert await third == "admitted"
                release_child.set()
                await task
            assert len(pool._active) == 1
    assert not pool._active


async def test_writer_excludes_overlapping_directories_without_blocking_other_projects(tmp_path):
    pool = RunAdmission(5, {})
    order = []

    async def access(root: Path, writer: bool, name: str):
        async with pool.run("a", root, child=True, writer=writer):
            order.append(name)

    async with asyncio.timeout(3):
        async with pool.run("a", tmp_path, child=True, writer=False):
            tasks = [
                asyncio.create_task(access(tmp_path / "sub", True, "writer")),
                asyncio.create_task(access(tmp_path, False, "reader")),
                asyncio.create_task(access(tmp_path.with_name("separate"), True, "separate")),
            ]
            await tasks[-1]
            assert order == ["separate"]
        await asyncio.gather(*tasks)
        assert order == ["separate", "writer", "reader"]
