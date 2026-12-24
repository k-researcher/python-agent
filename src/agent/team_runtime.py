"""Один встроенный исполнитель. Повторяем только разрешённые шаги."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from agent import model_health
from agent.config import get_settings
from agent.database import session_factory
from agent.model_config import SUPPORTED_TRANSPORTS, ResolvedModel, ResolvedModelRegistry
from agent.model_registry import effective_registry
from agent.models import AuthSession, Project, TeamRoom, User, utcnow
from agent.team_changes import apply_change, prepare
from agent.team_dialogue import EXCHANGE, Turn, dialogue, next_turn
from agent.team_materials import MAX_FILE_PAGE, Selection, evidence
from agent.team_protocol import (
    MAX_QUESTIONS,
    MAX_ROUNDS,
    CallError,
    Event,
    Role,
    Step,
    TeamError,
    consult,
    round_of,
    step_role,
)
from agent.team_providers import compatible
from agent.team_roles import lineup, reserve, reviewer, title, writer

settings = get_settings()
logger = logging.getLogger(__name__)

# A room without a run in progress can be continued or asked.
SETTLED = {"completed", "discussed", "unverified", "blocked", "stopped", "interrupted", "error"}
# Redacted excerpts live only in the active round, not in API events or logs.
MAX_ROUND_FINDINGS = 32
MAX_ROUND_EVIDENCE_CHARS = 160_000
MAX_TURN_INSPECTIONS = 16


@dataclass
class Execution:
    task: asyncio.Task[None]
    changed: asyncio.Event = field(default_factory=asyncio.Event)


running: dict[str, Execution] = {}


def notify(room_id: str) -> None:
    run = running.get(room_id)
    if run:
        run.changed.set()
        run.changed = asyncio.Event()


async def allowed(db: AsyncSession, owner: str, project_id: str) -> bool:
    if not settings.team_enabled or settings.execution_mode != "embedded":
        return False
    auth = await db.scalar(
        select(AuthSession).where(
            AuthSession.id_hash == owner,
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > utcnow(),
        )
    )
    if auth is None:
        return False
    if auth.user_id is not None:
        user = await db.get(User, auth.user_id)
        if not user or not user.enabled or not user.is_operator:
            return False
    project = await db.get(Project, project_id)
    return project is not None and project.workspace_id is None


def endpoint(url: str) -> str:
    """One spelling of an API address. Profiles of one provider share one trust."""
    parsed = urlsplit(url)
    host = parsed.netloc.lower()
    return urlunsplit((parsed.scheme.lower(), host, parsed.path.rstrip("/"), "", ""))


def free_of_charge(model: ResolvedModel) -> bool:
    """An operator can trust one model or explicitly opt in an entire API endpoint."""
    address = endpoint(model.base_url)
    return any(
        endpoint(url) == address and ("*" in names or model.model in names)
        for url, names in settings.team_free_models.items()
    )


def dialogue_limit(model: ResolvedModel) -> int:
    limit = settings.max_inference_steps
    return limit if free_of_charge(model) else min(limit, 12)


def step_limit(room: TeamRoom, models: dict[str, ResolvedModel]) -> int | float:
    if (getattr(room, "events", None) or [{}])[0].get("unlimited") and all(
        free_of_charge(m) for m in models.values()
    ):
        return math.inf
    if not dialogue(room) and not all(free_of_charge(m) for m in models.values()):
        return 6
    return min(dialogue_limit(m) for m in models.values())


def _ready(registry: ResolvedModelRegistry, name: str, role: str) -> ResolvedModel:
    model = registry.models.get(name)
    if (
        not model
        or not model.configured
        or (model.kind not in SUPPORTED_TRANSPORTS and not compatible(model))
        or model_health.health(name, model.base_url, model.model, registry.checksum) == "failed"
    ):
        raise TeamError(
            f"Профиль «{name}» ({role}) недоступен. "
            "Проверьте настройки моделей или выберите другой."
        )
    if settings.max_session_cost is not None and not free_of_charge(model):
        raise TeamError(
            f"На сервере задан лимит денег за сессию, а профиль «{name}» ({role}) "
            "оператор не объявил бесплатным. Обращения к моделям не было. Используйте "
            "обычную сессию или попросите оператора добавить адрес и модель этого профиля "
            "в AGENT_TEAM_FREE_MODELS."
        )
    return model


def _token_limit() -> None:
    if settings.max_session_tokens is not None:
        raise TeamError(
            "На сервере задан лимит токенов за сессию. Команда его не учитывает и не "
            "запускается: используйте обычную сессию."
        )


def participants(
    registry: ResolvedModelRegistry, room: TeamRoom, *, revision: str | None = None
) -> dict[str, ResolvedModel]:
    if settings.max_parallel_sessions < (1 if lineup(room) else 2):
        raise TeamError("Лимиты сервера не позволяют запустить обсуждение.")
    result = {role: _checked(registry, room, role, revision) for role in room.profiles}
    required = len(result) + reserve(room) if dialogue(room) else 6
    limit = step_limit(room, result)
    if not math.isinf(limit):
        limit = min(limit, settings.max_inference_steps)
    if limit < required:
        raise TeamError(f"Для этого состава нужно минимум {required} шагов. Доступно {limit}.")
    check = reviewer(room)
    if not check:
        return result
    critic = result[check]
    author = writer(room)
    assert author is not None
    others = [result[author]] if lineup(room) else [result["analyst"], result["lead"]]
    if any(
        (endpoint(critic.base_url), critic.model) == (endpoint(model.base_url), model.model)
        for model in others
    ):
        raise TeamError("Для независимой проверки нужна другая модель.")
    return result


def recovery(room: TeamRoom) -> Event:
    return dict((getattr(room, "events", None) or [{}])[0].get("recovery", {}))


def backups(
    registry: ResolvedModelRegistry, room: TeamRoom, team: dict[str, ResolvedModel]
) -> dict[str, ResolvedModel]:
    """A grant is bound to the original roster, registry and consented recipients."""
    policy = recovery(room)
    if (
        not policy.get("fallback")
        or any("previous_profiles" in e for e in room.events)
        or (room.events[0].get("fallback_revision") != registry.checksum)
    ):
        return {}
    if not policy.get("allow_fallback") or not math.isinf(step_limit(room, team)):
        raise TeamError("Для резерва нужен подтверждённый бесплатный состав.")
    result = {}

    def identity(m: ResolvedModel) -> tuple[str, str]:
        return endpoint(m.base_url), m.model

    for role, name in policy["fallback"].items():
        if role not in team:
            raise TeamError("Неизвестная роль резерва.")
        model = _ready(registry, name, title(room, role))
        if not free_of_charge(model) or identity(model) == identity(team[role]):
            raise TeamError("Выберите другую подтверждённую бесплатную модель для резерва.")
        result[role] = model
    check = reviewer(room)
    author = writer(room)
    if check and author:
        protected = [author] if lineup(room) else ["analyst", "lead"]
        identities = {identity(pool[r]) for r in protected for pool in (team, result) if r in pool}
        if any(identity(pool[check]) in identities for pool in (team, result) if check in pool):
            raise TeamError("Резерв должен сохранять независимость проверяющего.")
    return result


def round_timeout(room: TeamRoom, team: dict[str, ResolvedModel]) -> float | None:
    limits = []
    if settings.max_session_seconds is not None:
        limits.append(float(settings.max_session_seconds))
    if not all(free_of_charge(m) for m in team.values()):
        limits.append(300.0)
    if minutes := recovery(room).get("minutes"):
        limits.append(float(minutes * 60))
    return min(limits, default=None)


def repeated(a: str, b: str) -> bool:
    """Ignore formatting noise, but keep changes to code, numbers and operators."""

    def tokens(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text.casefold())

    x, y = tokens(a), tokens(b)
    if x == y:
        return True
    if min(len(x), len(y)) < 30:
        return False
    left = set(zip(x, x[1:], x[2:], strict=False))
    right = set(zip(y, y[1:], y[2:], strict=False))
    return len(left & right) > 0.94 * len(left | right)


def stalled(snapshot: TeamRoom, event: Event) -> bool:
    kind = event["kind"]
    if kind not in {"review", "recheck", "share", "ask"} or (
        kind in {"review", "recheck"} and event.get("verdict") != "revise"
    ):
        return False
    number = round_of(snapshot)
    previous = [e for e in snapshot.events if e.get("round", 1) == number]
    if kind in {"review", "recheck"}:
        drafts = [e["text"] for e in previous if e["kind"] in {"draft", "revision"}]
        if len(drafts) < 2 or not repeated(*drafts[-2:]):
            return False
    return any(
        e["role"] == event["role"]
        and e.get("to") == event.get("to")
        and (e["kind"] == kind or (kind == "recheck" and e["kind"] == "review"))
        and repeated(e["text"], event["text"])
        for e in previous[-16:]
    )


def participant(
    registry: ResolvedModelRegistry, room: TeamRoom, role: str, *, revision: str | None = None
) -> ResolvedModel:
    """The one participant of a question. The others are not called and do not block it."""
    return _checked(registry, room, role, revision)


def _checked(
    registry: ResolvedModelRegistry, room: TeamRoom, role: str, revision: str | None
) -> ResolvedModel:
    _token_limit()
    if registry.checksum != (revision or room.revision):
        raise TeamError("Настройки моделей изменились. Обновите список участников.")
    return _ready(registry, room.profiles[role], title(room, role).lower())


def consent_key(models: dict[str, ResolvedModel], room: TeamRoom | None = None) -> str:
    """Short fingerprint of the destinations. A changed destination needs a new consent."""
    pairs = sorted((role, endpoint(m.base_url), m.model) for role, m in models.items())
    payload = json.dumps(
        [
            pairs,
            room.id,
            room.version,
            room.profiles,
            step_limit(room, models),
            lineup(room),
            recovery(room),
        ]
        if room
        else pairs,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Stalled(TeamError):
    pass


class Finished(Exception):
    """Остановка, смена доступа или удаление проекта опередили ответ."""


async def commit_changes(
    db: AsyncSession, room: TeamRoom, draft: Event, manual: int | None = None
) -> list[Event]:
    """Run under the room version lock, after review or explicit confirmation."""
    patches = draft.get("patches", [])
    scope = room.events[0]
    project = await db.get(Project, room.project_id)
    if not project or not await allowed(db, room.owner, room.project_id):
        raise Finished
    roots = scope.get("roots")
    if roots and roots[0] and roots[0] != project.root_path:
        raise TeamError("Папка проекта изменилась.")
    registry = await effective_registry(db, settings)
    if room.revision != registry.checksum:
        raise TeamError("Настройки изменились. Повторите разбор.")
    results = []
    for index, patch in enumerate(patches):
        if manual is None and patch.get("access") != "auto":
            continue
        if manual is not None and index != manual:
            continue
        item = apply_change(scope, patch, list(registry.models.values()))
        results.append({"index": index, "draft": draft["seq"], **item})
    return results


async def apply_reviewed(room: TeamRoom, draft_seq: int, index: int) -> None:
    async with session_factory() as db, db.begin():
        locked = await db.scalar(
            update(TeamRoom)
            .where(
                TeamRoom.id == room.id,
                TeamRoom.version == room.version,
                TeamRoom.slot.is_(None),
            )
            .values(version=room.version + 1)
            .returning(TeamRoom.id)
        )
        if not locked or room.status not in {"completed", "unverified"}:
            raise Finished
        draft = next((e for e in reversed(room.events) if e["kind"] in {"draft", "revision"}), None)
        if (
            not draft
            or draft["seq"] != draft_seq
            or draft.get("round", 1) != round_of(room)
            or index >= len(draft.get("patches", []))
            or "error" in draft["patches"][index]
        ):
            raise Finished
        if any(
            r["draft"] == draft_seq and r["index"] == index
            for e in room.events
            for r in e.get("applied", [])
        ):
            raise Finished
        results = await commit_changes(db, room, draft, index)
        entry = {
            "seq": room.version + 1,
            "at": utcnow().isoformat(),
            "kind": "applied",
            "role": "system",
            "round": round_of(room),
            "applied": results,
            "text": results[0].get("error", "Правка применена."),
        }
        await db.execute(
            update(TeamRoom).where(TeamRoom.id == room.id).values(events=[*room.events, entry])
        )
    notify(room.id)


async def append(
    room_id: str,
    owner: str,
    event: Event,
    *,
    status: str | None = None,
    terminal: bool = False,
    resume: bool = False,
    expected: int | None = None,
    revision: str | None = None,
) -> TeamRoom:
    # Два ответа, уточнение и остановка могут прийти с одним номером версии.
    # При конфликте повторяется только сохранение, вызов модели уже состоялся.
    while True:
        async with session_factory() as db:
            room = await db.get(TeamRoom, room_id)
            if not room or room.owner != owner:
                raise Finished
            if not await allowed(db, owner, room.project_id):
                raise Finished
            if expected is not None and expected != room.version:
                raise InboxChanged
            number = round_of(room)
            if resume:
                if room.slot is not None:
                    raise TeamError("Обсуждение уже идёт. Обновите страницу.")
                if room.status not in SETTLED:
                    raise TeamError("Обсуждение ещё не закончилось. Обновите страницу.")
                busy = "Другое обсуждение уже идёт. Дождитесь его конца или остановите его."
                if await db.scalar(select(TeamRoom.id).where(TeamRoom.slot == 1)):
                    raise TeamError(busy)
                if event["kind"] == "followup" and number >= MAX_ROUNDS:
                    raise TeamError(
                        f"Достигнут предел раундов ({MAX_ROUNDS}). Начните новую задачу."
                    )
                if event["kind"] == "question" and _questions(room) >= MAX_QUESTIONS:
                    raise TeamError(
                        f"Достигнут предел вопросов ({MAX_QUESTIONS}). Начните новую задачу."
                    )
            elif room.slot is None:
                raise Finished
            if event["kind"] == "note":
                if event.get("to", "lead") not in (*room.profiles, "all"):
                    raise TeamError("Адресат больше не входит в команду.")
                notes = [
                    e for e in room.events if e["kind"] == "note" and e.get("round", 1) == number
                ]
                for note in notes:
                    if note["request_id"] == event["request_id"]:
                        if note["text"] != event["text"] or note.get("to", "lead") != event.get(
                            "to", "lead"
                        ):
                            raise TeamError("Это уточнение уже отправлено с другим текстом.")
                        return room
                if room.status == "parallel" and event.get("to", "lead") != "lead":
                    raise TeamError("В этом режиме уточнения принимает ведущий.")
                if room.status not in {"parallel", "dialogue"} or len(notes) >= 3:
                    raise TeamError("Ведущий уже начал ответ или принято три уточнения.")
            entry = dict(
                event,
                seq=room.version + 1,
                at=utcnow().isoformat(),
                round=number + (event["kind"] == "followup"),
            )
            held = TeamRoom.slot.is_(None) if resume else TeamRoom.slot == 1
            values: dict[str, object] = {
                "status": status or room.status,
                "events": [*room.events, entry],
                "version": room.version + 1,
                "slot": 1 if resume else None if terminal else 1,
            }
            if revision is not None:
                values["revision"] = revision
            if resume and event["kind"] == "followup" and "profiles" in event:
                values["profiles"] = event["profiles"]
                entry["previous_profiles"] = room.profiles
                entry["previous_revision"] = room.revision
            try:
                changed = await db.scalar(
                    update(TeamRoom)
                    .where(TeamRoom.id == room_id, TeamRoom.version == room.version, held)
                    .values(**values)
                    .returning(TeamRoom.id)
                )
                if changed and event.get("verdict") == "accept" and terminal:
                    draft = next(
                        e for e in reversed(room.events) if e["kind"] in {"draft", "revision"}
                    )
                    if any(p.get("access") == "auto" for p in draft.get("patches", [])):
                        entry["applied"] = await commit_changes(db, room, draft)
                        await db.execute(
                            update(TeamRoom)
                            .where(TeamRoom.id == room_id)
                            .values(events=[*room.events[:-1], entry])
                        )
                await db.commit()
            except IntegrityError:
                await db.rollback()
                raise TeamError(
                    "Другое обсуждение уже идёт. Дождитесь его конца или остановите его."
                ) from None
            if changed:
                notify(room_id)
                return room


def _questions(room: TeamRoom) -> int:
    return sum(e["kind"] == "question" for e in room.events)


async def interrupt(start: TeamRoom | None = None) -> None:
    # Пока завершался прежний запуск, пользователь мог уже начать следующий раунд.
    while True:
        async with session_factory() as db:
            query = update(TeamRoom).where(TeamRoom.slot == 1)
            if start is not None:
                live = await db.get(TeamRoom, start.id)
                if (
                    not live
                    or not live.slot
                    or any(
                        e["seq"] > start.version and e["kind"] in {"followup", "question", "resume"}
                        for e in live.events
                    )
                ):
                    return
                query = query.where(TeamRoom.id == start.id, TeamRoom.version == live.version)
            changed = await db.scalar(
                query.values(
                    slot=None, status="interrupted", version=TeamRoom.version + 1
                ).returning(TeamRoom.id)
            )
            await db.commit()
            if start is None or changed:
                return


async def recover_teams() -> None:
    await interrupt()


async def shutdown_teams() -> None:
    tasks = [run.task for run in running.values()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class InboxChanged(Exception):
    """После чтения истории успели записать новое сообщение."""


async def discuss(
    start: TeamRoom,
    invoke: Callable[[Step | Turn, TeamRoom], Coroutine[Any, Any, Event]],
    turns: float,
) -> TeamRoom | None:
    active: dict[Role, asyncio.Task[Event]] = {}
    try:
        while True:
            signal = running[start.id].changed
            for role, task in list(active.items()):
                if task.done():
                    del active[role]
                    await append(start.id, start.owner, task.result())
            async with session_factory() as db:
                room = await db.get(TeamRoom, start.id)
                if not room or not room.slot or room.status != "dialogue":
                    raise Finished
            number = round_of(room)
            used = spent_steps(room)
            free = turns - used - len(active)
            pending = [
                job
                for role in room.profiles
                if role not in active
                if (job := next_turn(room, role, free)) is not None
            ]
            # First give every participant a turn, then prioritise pending questions.
            spoken = {e["role"] for e in room.events if e.get("round", 1) == number}
            pending.sort(key=lambda job: (job.role in spoken, job.question is None))
            capacity = min(free, settings.max_parallel_sessions - len(active))
            for job in pending[: max(0, int(capacity))]:
                active[job.role] = asyncio.create_task(invoke(job, room))
            if not active:
                try:
                    if pending:
                        await append(
                            start.id,
                            start.owner,
                            {
                                "role": "system",
                                "kind": "limit",
                                "text": "Остались необработанные сообщения. Нужен следующий раунд.",
                            },
                            status="blocked",
                            terminal=True,
                            expected=room.version,
                        )
                        return None
                    summarize = writer(room) is not None
                    return await append(
                        start.id,
                        start.owner,
                        {"kind": "handoff", "role": "system", "text": "Все сообщения учтены."},
                        status="draft" if summarize else "discussed",
                        terminal=not summarize,
                        expected=room.version,
                    )
                except InboxChanged:
                    continue
            # Уточнение человека будит свободного адресата, даже когда другие ещё отвечают.
            wake = asyncio.create_task(signal.wait())
            try:
                await asyncio.wait([wake, *active.values()], return_when=asyncio.FIRST_COMPLETED)
            finally:
                wake.cancel()
                await asyncio.gather(wake, return_exceptions=True)
    finally:
        for task in active.values():
            task.cancel()
        await asyncio.gather(*active.values(), return_exceptions=True)


def spent_steps(room: TeamRoom) -> int:
    number = round_of(room)
    calls = EXCHANGE | {
        "analysis",
        "challenge",
        "draft",
        "review",
        "revision",
        "recheck",
        "attempt",
        "inspection",
    }
    return sum(e["kind"] in calls and e.get("round", 1) == number for e in room.events)


def resume_stage(room: TeamRoom) -> str:
    number = round_of(room)
    events = [e for e in room.events if e.get("round", 1) == number]
    kinds = {e["kind"] for e in events}
    if "handoff" not in kinds:
        return "dialogue" if dialogue(room) else "parallel"
    for e in reversed(events):
        if e["kind"] in {"review", "recheck"}:
            return "revision"
        if e["kind"] in {"draft", "revision"}:
            return "review" if e["kind"] == "draft" else "recheck"
    return "draft"


async def _rounds(start: TeamRoom, pinned: dict[str, ResolvedModel]) -> None:
    limit = step_limit(start, pinned)
    used = spent_steps(start)
    policy = recovery(start)
    async with session_factory() as db:
        reserve_models = backups(await effective_registry(db, settings), start, pinned)
    switched = {
        e["participant"]
        for e in start.events
        if e["kind"] == "fallback" and e.get("round", 1) == round_of(start)
    }
    if not switched.issubset(reserve_models):
        raise TeamError("Настройки резерва изменились.")

    # All participants of this consented round can reuse the same source evidence.
    # Do not carry live excerpts across rounds (the project or recipients may change).
    observations: list[Event] = []
    omitted = 0
    # Use a page size that also fits the least-capacious participant or approved reserve.
    min_context = min(m.context_window for m in [*pinned.values(), *reserve_models.values()])
    page_chars = min(MAX_FILE_PAGE, max(1024, min_context * 2 - 2048))
    initial: list[Event] = next(
        (e["materials"] for e in reversed(start.events) if "materials" in e), []
    )
    versions = {
        item["path"]: item["source_version"] for item in initial if item.get("source_version")
    }

    def remember(query: Selection, snippets: list[dict[str, object]]) -> None:
        nonlocal omitted
        # Refresh the requested result at the end so it survives prompt compaction.
        key = query.model_dump()
        # A multi-page read must not silently combine versions of a changing file.
        for item in snippets:
            path, version = item["path"], item.get("source_version")
            if version and path in versions and versions[path] != version:
                raise Stalled(f"Файл {path} изменился при чтении. Начните новый раунд.")
            if version:
                versions[path] = version
        observations[:] = [item for item in observations if item["query"] != key]
        observations.append({"query": key, "results": snippets})
        while len(observations) > MAX_ROUND_FINDINGS or (
            len(observations) > 1
            and sum(len(json.dumps(item, ensure_ascii=False)) for item in observations)
            > MAX_ROUND_EVIDENCE_CHARS
        ):
            observations.pop(0)
            omitted += 1

    async def turn(step: Step | Turn, snapshot: TeamRoom) -> Event:
        nonlocal used
        role = step_role(snapshot, step)
        attempt = 0
        guidance = ""
        compact = False
        requested: dict[tuple[str, int], list[dict[str, object]]] = {}
        seen_results: set[str] = set()
        reading_closed = False
        blocked_reason = ""
        roots = (snapshot.events or [{}])[0].get("roots", [])
        remaining = (
            reserve(start)
            if isinstance(step, Turn)
            else {
                "analysis": 3,
                "challenge": 3,
                "draft": int(bool(reviewer(start))),
                "revision": 1,
            }.get(step, 0)
        )
        while True:
            async with session_factory() as db:
                live = await db.get(TeamRoom, start.id)
                if (
                    not live
                    or live.slot is None
                    or not await allowed(db, start.owner, start.project_id)
                ):
                    raise Finished
                registry = await effective_registry(db, settings)
                current = participants(registry, live)
                if (
                    current != pinned
                    or step_limit(live, current) != limit
                    or backups(registry, live, current) != reserve_models
                ):
                    raise TeamError("Параметры участника изменились. Обсуждение прервано.")
                if roots and roots[0]:
                    project = await db.get(Project, start.project_id)
                    if not project or project.root_path != roots[0]:
                        raise TeamError("Папка проекта изменилась. Начните новое обсуждение.")
                all_models = list(registry.models.values())
            if used >= limit:
                raise TeamError("Достигнут предел шагов раунда. Нужен следующий раунд.")
            used += 1
            active = pinned | {key: reserve_models[key] for key in switched}
            model = active[role]
            try:
                event = await consult(
                    snapshot,
                    step,
                    active,
                    guidance=guidance,
                    compact=compact,
                    extended=bool(attempt),
                    inspect=(
                        bool(roots)
                        and not reading_closed
                        and len(requested) < MAX_TURN_INSPECTIONS
                        and used + remaining < limit
                    ),
                    observations=list(observations),
                    observations_omitted=omitted,
                )
                if stalled(snapshot, event):
                    raise CallError(
                        f"{title(snapshot, role)} · {model.id} — повтор без новых данных.",
                        {
                            "participant": role,
                            "profile": model.id,
                            "error_kind": "repetition",
                            "step": event["kind"],
                            "prompt_tokens": event["prompt_tokens"],
                            "completion_tokens": event["completion_tokens"],
                        },
                        transient=True,
                    )
                if event["kind"] in {"draft", "revision"}:
                    patches = await asyncio.to_thread(
                        prepare, (snapshot.events or [{}])[0], event["text"], all_models
                    )
                    if patches:
                        event["patches"] = patches
                if event["kind"] != "inspection":
                    return event
                query = Selection(search=event["text"], line=event["line"], page_chars=page_chars)
                # If the model repeats an exact read, advance to the next unread
                # page instead of searching the same file again.
                key = (query.search, query.line)
                original_line = query.line
                while key in requested:
                    previous = next(
                        (
                            item
                            for item in requested[key]
                            if item.get("path") == query.search and item.get("exact")
                        ),
                        None,
                    )
                    next_line = previous.get("next_line") if previous else None
                    if not isinstance(next_line, int) or next_line <= query.line:
                        break
                    query = query.model_copy(update={"line": next_line})
                    key = (query.search, query.line)
                if key in requested:
                    snippets = requested[key]
                    reading_closed = True
                    blocked_reason = (
                        f"Запрос {query.search}, строка {query.line}, уже выполнен. "
                        "Новых материалов нет."
                    )
                    guidance = (
                        "Последний запрос уже выполнен. Заверши текущий шаг, назови "
                        "конкретное ограничение и не выдавай непроверенные выводы за факты."
                    )
                else:
                    cached = next(
                        (item for item in observations if item["query"] == query.model_dump()),
                        None,
                    )
                    try:
                        snippets = (
                            cached["results"]
                            if cached is not None
                            else await asyncio.to_thread(evidence, roots, query, all_models)
                        )
                    except (ValueError, RuntimeError, OSError):
                        raise TeamError(
                            "Папка недоступна. Проверьте подключённые каталоги."
                        ) from None
                    requested[key] = snippets
                    results = {
                        json.dumps(item, ensure_ascii=False, sort_keys=True) for item in snippets
                    }
                    if not results or results <= seen_results:
                        # One final answer is allowed, but do not spend more calls
                        # asking the same thing or mislabel missing data as a dispute.
                        reading_closed = True
                        blocked_reason = (
                            f"Запрос {query.search}, строка {query.line}, не дал новых материалов."
                        )
                        guidance = (
                            "Последний запрос не дал новых материалов. Заверши шаг "
                            "и явно укажи, каких исходников не хватает."
                        )
                    else:
                        seen_results.update(results)
                        guidance = (
                            f"Повтор чтения заменён продолжением со строки {query.line}."
                            if query.line != original_line
                            else ""
                        )
                    remember(query, snippets)
                event["line"] = query.line
                event["sources"] = [item["path"] for item in snippets]
                event["inspection_status"] = "no_new_data" if reading_closed else "read"
                await append(start.id, start.owner, event)
                attempt = 0
                continue
            except CallError as error:
                info = error.info
                code = info["error_kind"]
                if code == "inspection_unavailable":
                    await append(
                        start.id,
                        start.owner,
                        {"role": "system", "kind": "attempt", **info, "text": str(error)},
                    )
                    raise Stalled(
                        blocked_reason
                        or "Не хватает материалов, лимит чтения на этом шаге исчерпан."
                    ) from None
                stuck = code == "repetition"
                budget = used + remaining < limit
                eligible = error.transient and budget and free_of_charge(model)
                again = eligible and attempt < policy.get("retries", 2)
                reserve_model = reserve_models.get(role)
                switch = (
                    eligible
                    and not again
                    and reserve_model is not None
                    and role not in switched
                    and code != "rate_limit"
                )
                delay = max(
                    info.get("retry_after", 0), (1 if code == "rate_limit" else 0.25) * 2**attempt
                )
                suffix = (
                    f" Повтор {attempt + 1} из {policy.get('retries', 2)} через {delay:g} с."
                    if again
                    else ""
                )
                await append(
                    start.id,
                    start.owner,
                    {
                        "role": "system",
                        "kind": "attempt",
                        **info,
                        "text": str(error) + suffix,
                        "retrying": again or switch or stuck,
                    },
                )
                if stuck:
                    guidance = (
                        "Нужен новый факт или контрпример. Избегай повторов и тех же запросов."
                        if attempt == 0
                        else "Проверь альтернативную гипотезу по исходникам или тестам. "
                        "Если новых данных нет, зафиксируй нерешённый риск и заверши обмен."
                    )
                elif code == "context_overflow":
                    compact = True
                elif code == "length":
                    guidance = "Предыдущий ответ обрезан. Ответь короче, сохраняя формат и вывод."
                elif code in {"empty", "llm_empty_response"}:
                    guidance = "Дай непустой краткий итог в требуемом формате."
                if switch and reserve_model:
                    if info.get("retry_after"):
                        await asyncio.sleep(delay)
                    await append(
                        start.id,
                        start.owner,
                        {
                            "role": "system",
                            "kind": "fallback",
                            "participant": role,
                            "profile": reserve_model.id,
                            "text": f"{title(snapshot, role)} · {model.id} → {reserve_model.id}",
                        },
                    )
                    switched.add(role)
                    attempt = 0
                    continue
                if not again:
                    if stuck:
                        if isinstance(step, Turn) and not step.question:
                            return {
                                "role": role,
                                "profile": model.id,
                                "kind": "ready",
                                "text": "Повтор без новых данных. Спор не разрешён.",
                                "responds_to": [e["seq"] for e in step.context],
                            }
                        raise Stalled(
                            "Не удалось разрешить спор. Нужны новые данные или смена участника."
                        ) from None
                    raise
                attempt += 1
                await asyncio.sleep(delay)

    async def record(event: Event, status: str | None = None, *, end: bool = False) -> TeamRoom:
        return await append(start.id, start.owner, event, status=status, terminal=end)

    async def opening(step: Step) -> None:
        await record(await turn(step, start))

    number = round_of(start)
    done = {e["kind"]: e for e in start.events if e.get("round", 1) == number}
    if "handoff" in done:
        snapshot = start
    elif dialogue(start):
        combined = await discuss(start, turn, limit - reserve(start))
        if combined is None or not writer(start):
            return
        snapshot = combined
    else:
        async with asyncio.TaskGroup() as group:
            if "analysis" not in done:
                group.create_task(opening("analysis"))
            if "challenge" not in done:
                group.create_task(opening("challenge"))
        snapshot = await record(
            {"kind": "handoff", "role": "system", "text": "Ведущий получил материалы."}, "draft"
        )
    if not reviewer(start):
        await record(await turn("draft", snapshot), "unverified", end=True)
        return
    while True:
        stage = resume_stage(snapshot)
        if stage in {"draft", "revision"}:
            check: Step = "review" if stage == "draft" else "recheck"
            snapshot = await record(
                await turn("draft" if stage == "draft" else "revision", snapshot), check
            )
        else:
            check = "review" if stage == "review" else "recheck"
        review = await turn(check, snapshot)
        if review["verdict"] == "accept":
            await record(review, "completed", end=True)
            return
        if (
            review["verdict"] == "blocked"
            or limit - used < 2
            or (check == "recheck" and not all(free_of_charge(m) for m in pinned.values()))
        ):
            await record(review, "blocked", end=True)
            return
        snapshot = await record(review, "revision")


def _failure(errors: BaseExceptionGroup[BaseException]) -> str | None:
    """Message for the room, or None when the room is gone and nothing is to record."""
    first = errors.exceptions[0]
    if isinstance(first, TeamError):
        return str(first)
    if isinstance(first, Finished):
        return None
    if isinstance(first, TimeoutError):
        return "Истекло время обсуждения."
    logger.warning("Team call failed (%s)", type(first).__name__)
    return "Участник не ответил. Автоматического повтора не будет."


async def execute(room: TeamRoom, models: dict[str, ResolvedModel]) -> None:
    try:
        try:
            async with asyncio.timeout(round_timeout(room, models)):
                await _rounds(room, models)
            return
        except* Stalled as stalled_errors:
            await append(
                room.id,
                room.owner,
                {"kind": "limit", "role": "system", "text": str(stalled_errors.exceptions[0])},
                status="blocked",
                terminal=True,
            )
            message = None
        except* Exception as errors:
            message = _failure(errors)
        if message is not None:
            await append(
                room.id,
                room.owner,
                {"kind": "error", "role": "system", "text": message},
                status="error",
                terminal=True,
            )
    except Finished:
        pass
    finally:
        await interrupt(room)


async def answer(room: TeamRoom, role: Role, model: ResolvedModel, settled: str) -> None:
    """One participant answers the user. Nobody else is called."""
    try:
        try:
            async with asyncio.timeout(min(120, settings.max_session_seconds or 120)):
                async with session_factory() as db:
                    live = await db.get(TeamRoom, room.id)
                    if (
                        not live
                        or live.slot is None
                        or not await allowed(db, room.owner, room.project_id)
                    ):
                        raise Finished
                    # The room may be older than the settings. The pinned model is what
                    # the user agreed to send the question to.
                    registry = await effective_registry(db, settings)
                    current = participant(registry, live, role, revision=registry.checksum)
                    if current != model:
                        raise TeamError("Параметры участника изменились. Ответ не запрошен.")
                event = await consult(live, "question", {role: model}, role=role)
                await append(room.id, room.owner, event, status=settled, terminal=True)
            return
        except* Exception as errors:
            message = _failure(errors)
        if message is not None:
            # The discussion keeps its result. Only the question failed.
            await append(
                room.id,
                room.owner,
                {"kind": "error", "role": "system", "text": message},
                status=settled,
                terminal=True,
            )
    except Finished:
        pass
    finally:
        await interrupt(room)


def _start(coroutine: Coroutine[Any, Any, None], room_id: str) -> None:
    def cleanup(task: asyncio.Task[None]) -> None:
        current = running.get(room_id)
        if current and current.task is task:
            notify(room_id)
            running.pop(room_id, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Team executor stopped (%s)", type(task.exception()).__name__)

    task = asyncio.create_task(coroutine)
    running[room_id] = Execution(task)
    task.add_done_callback(cleanup)


def launch(room: TeamRoom, models: dict[str, ResolvedModel]) -> None:
    _start(execute(room, models), room.id)


def launch_answer(room: TeamRoom, role: Role, model: ResolvedModel, settled: str) -> None:
    _start(answer(room, role, model, settled), room.id)
