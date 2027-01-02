"""Process-local admission. Only runnable sessions consume capacity."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProfileUsage:
    limit: int
    effective_limit: int
    active: int
    queued: int


@dataclass(frozen=True)
class AdmissionSnapshot:
    global_limit: int
    active: int
    queued: int
    profiles: dict[str, ProfileUsage]


@dataclass(eq=False)
class _Request:
    profile: str | None
    root: Path
    child: bool
    writer: bool
    owner: asyncio.Task[object] | None = field(default_factory=asyncio.current_task)
    ready: asyncio.Event = field(default_factory=asyncio.Event)

    def conflicts(self, other: _Request) -> bool:
        # A writable child requires the whole tree. Root sessions can dispatch
        # background readers without waiting for their own turn to finish.
        if not ((self.child and self.writer) or (other.child and other.writer)):
            return False
        return self.root.is_relative_to(other.root) or other.root.is_relative_to(self.root)


class RunAdmission:
    """Reserve all resources together, in arrival order among eligible jobs."""

    def __init__(self, capacity: int, limits: dict[str, int]) -> None:
        self.capacity = capacity
        self.limits = limits.copy()
        self._active: set[_Request] = set()
        self._queue: list[_Request] = []

    def _limit(self, profile: str | None) -> int:
        return self.limits.get(profile, 5) if profile else self.capacity

    def snapshot(self, public_profiles: Iterable[str]) -> AdmissionSnapshot:
        """Count permits synchronously. Only catalogue IDs may leave the scheduler."""
        active = Counter(item.profile for item in self._active)
        queued = Counter(item.profile for item in self._queue)
        profiles = {}
        for profile in public_profiles:
            limit = self._limit(profile)
            profiles[profile] = ProfileUsage(
                limit, min(limit, self.capacity), active[profile], queued[profile]
            )
        return AdmissionSnapshot(self.capacity, len(self._active), len(self._queue), profiles)

    def _dispatch(self) -> None:
        # No await between testing capacity and granting a reservation.
        earlier: list[_Request] = []
        for item in self._queue.copy():
            if len(self._active) >= self.capacity:
                break
            active = self._active
            limit = self._limit(item.profile)
            if (
                sum(other.profile == item.profile for other in active) >= limit
                or any(item.conflicts(other) for other in active)
                or any(item.conflicts(other) for other in earlier)
            ):
                earlier.append(item)
                continue
            self._queue.remove(item)
            self._active.add(item)
            item.ready.set()

    def _release(self, item: _Request) -> None:
        if item in self._active:
            self._active.remove(item)
        elif item in self._queue:
            self._queue.remove(item)
        self._dispatch()

    async def _acquire(self, item: _Request) -> None:
        item.ready.clear()
        self._queue.append(item)
        self._dispatch()
        try:
            await item.ready.wait()
        except asyncio.CancelledError:
            # Cancellation can race with ready.set() before the waiter resumes.
            self._release(item)
            raise

    @asynccontextmanager
    async def run(
        self, profile: str | None, root: Path, *, child: bool, writer: bool
    ) -> AsyncIterator[None]:
        item = _Request(profile, root, child, writer)
        await self._acquire(item)
        try:
            yield
        finally:
            self._release(item)

    @asynccontextmanager
    async def waiting(self) -> AsyncIterator[None]:
        """Release the parent's entire reservation, including its profile and directory."""
        task = asyncio.current_task()
        item = next((req for req in self._active if req.owner is task), None)
        if item is None:
            # A direct caller outside a scheduled run has nothing to surrender.
            yield
            return
        self._release(item)
        try:
            yield
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._acquire(item)
            raise
        else:
            await self._acquire(item)
