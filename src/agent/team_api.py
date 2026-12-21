"""Доступ к личным обсуждениям через действующий вход в браузере."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from agent.database import session_factory
from agent.model_registry import effective_registry
from agent.models import TeamRoom
from agent.team_dialogue import dialogue
from agent.team_protocol import (
    MAX_QUESTIONS,
    MAX_ROUNDS,
    TeamError,
    round_of,
    sanitize,
)
from agent.team_roles import (
    Lineup,
    RoleEdit,
    RoleInput,
    freeze,
    library,
    lineup,
    reserve,
    save_role,
)
from agent.team_runtime import (
    Finished,
    InboxChanged,
    allowed,
    append,
    consent_key,
    launch,
    launch_answer,
    participant,
    participants,
    running,
    settings,
    step_limit,
)


async def access(request: Request, project_id: str, response: Response) -> str:
    response.headers["Cache-Control"] = "no-store"
    owner = getattr(request.state, "auth_id", None)
    async with session_factory() as db:
        if not isinstance(owner, str) or not await allowed(db, owner, project_id):
            raise HTTPException(404, "Обсуждения недоступны для этого проекта.")
    return owner


Owner = Annotated[str, Depends(access)]
router = APIRouter(prefix="/api/projects/{project_id}/team")


@router.get("/roles")
async def list_roles(project_id: str, owner: Owner) -> list[dict[str, Any]]:
    async with session_factory() as db:
        return await library(db, project_id)


async def _write_role(
    project_id: str, payload: RoleInput, role_id: str | None = None
) -> dict[str, Any]:
    async with session_factory() as db:
        models = list((await effective_registry(db, settings)).models.values())
        if any(sanitize(value, models) != value for value in (payload.name, payload.instruction)):
            raise HTTPException(422, "Уберите секреты из роли.")
        return await save_role(db, project_id, payload, role_id)


@router.post("/roles", status_code=201)
async def create_role(project_id: str, payload: RoleInput, owner: Owner) -> dict[str, Any]:
    return await _write_role(project_id, payload)


@router.put("/roles/{role_id}")
async def update_role(
    project_id: str, role_id: str, payload: RoleEdit, owner: Owner
) -> dict[str, Any]:
    return await _write_role(project_id, payload, role_id)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request_id: UUID


class Profiles(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    analyst: str = Field(min_length=1, max_length=100)
    critic: str = Field(min_length=1, max_length=100)
    lead: str = Field(min_length=1, max_length=100)


class StartBase(Command):
    goal: str = Field(min_length=1, max_length=4000)
    revision: str = Field(min_length=1, max_length=128)
    steps: int | None = Field(default=None, ge=1)
    share: Literal[True]


class Start(StartBase, Profiles):
    mode: Literal["structured", "dialogue"] = "structured"


class DialogueStart(StartBase):
    mode: Literal["dialogue"]
    lineup: Lineup


class Consent(Command):
    """A new run of an existing room: the user agrees once more to the destinations."""

    text: str = Field(min_length=1, max_length=4000)
    share: Literal[True]
    consent: str = Field(min_length=16, max_length=16)


class Follow(Consent):
    revision: str = Field(min_length=1, max_length=128)
    profiles: Profiles | Lineup | None = None


class Question(Consent):
    role: str = Field(min_length=1, max_length=32)
    text: str = Field(min_length=1, max_length=2000)


class Note(Command):
    to: str = Field(default="lead", min_length=1, max_length=32)
    text: str = Field(min_length=1, max_length=800)


def public(room: TeamRoom, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    # Keep old messages attributed to the profile that actually wrote them.
    team = lineup(room)
    profiles = room.profiles
    snapshots = {e["round"]: e["lineup"] for e in room.events if "lineup" in e}
    names: dict[int, dict[str, str]] = {}
    for number in range(1, round_of(room) + 1):
        names[number] = (
            {key: role["name"] for key, role in snapshots[number]["roles"].items()}
            if number in snapshots
            else names.get(number - 1, {})
        )
    events = []
    for event in reversed(room.events):
        event = {k: v for k, v in event.items() if k != "lineup"}
        titles = names[event.get("round", 1)]
        if event["role"] in titles:
            event["title"] = titles[event["role"]]
        if event.get("to") in titles:
            event["recipient"] = titles[event["to"]]
        if event["role"] in profiles:
            event = {**event, "profile": profiles[event["role"]]}
        events.append(event)
        profiles = event.get("previous_profiles", profiles)
    return {
        "id": room.id,
        "goal": room.goal,
        "profiles": room.profiles,
        "lineup": team["selection"] if team else None,
        "titles": names[round_of(room)],
        "reserve": reserve(room),
        "status": room.status,
        "version": room.version,
        "events": events[::-1],
        "active": room.slot is not None,
        "mode": "dialogue" if dialogue(room) else "structured",
        "round": round_of(room),
        "rounds_left": max(0, MAX_ROUNDS - round_of(room)),
        "questions_left": max(0, MAX_QUESTIONS - _questions(room)),
        **(extra or {}),
    }


async def owned(project_id: str, owner: str, room_id: str) -> TeamRoom:
    async with session_factory() as db:
        room = await db.get(TeamRoom, room_id)
        if room is None or room.owner != owner or room.project_id != project_id:
            raise HTTPException(404, "Обсуждение не найдено.")
        return room


async def options(room: TeamRoom) -> dict[str, Any]:
    """What the user may do with a finished room, and the reason when something is closed.

    The destinations are read again from the current settings. The page shows them and
    sends back their fingerprint with the next request. A participant that cannot be
    called does not close a question to another one.
    """
    if room.slot is not None:
        return {}
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
    consent: dict[str, Any] = {"team": None}
    issues: dict[str, str] = {}
    for role in room.profiles:
        try:
            model = participant(registry, room, role, revision=registry.checksum)
        except TeamError as error:
            consent[role] = None
            issues[role] = str(error)
        else:
            consent[role] = consent_key({role: model}, room if lineup(room) else None)
    steps = None
    try:
        team = participants(registry, room, revision=registry.checksum)
        consent["team"] = consent_key(team, room)
        steps = step_limit(room, team)
    except TeamError as error:
        issues["team"] = str(error)
    return {"consent": consent, "issues": issues, "steps": steps}


def _questions(room: TeamRoom) -> int:
    return sum(e["kind"] == "question" for e in room.events)


async def current(room: TeamRoom) -> dict[str, Any]:
    """The room as every endpoint returns it: a finished room also shows what is allowed."""
    return public(room, {} if room.slot else await options(room))


async def _replayed(
    room: TeamRoom,
    kind: str,
    request_id: str,
    text: str,
    to: str | None = None,
    profiles: Profiles | Lineup | None = None,
) -> dict[str, Any] | None:
    """The same request came again after a lost answer: nothing is sent twice."""
    for event in room.events:
        if event["kind"] == kind and event.get("request_id") == request_id:
            if (
                event["text"] != text
                or event.get("to") != to
                or (event["lineup"]["selection"] if "lineup" in event else event.get("profiles"))
                != (profiles.model_dump() if profiles else None)
            ):
                raise HTTPException(409, "Сообщение уже отправлено с другим текстом или адресатом.")
            return await current(room)
    return None


@router.get("")
async def history(project_id: str, owner: Owner) -> list[dict[str, str]]:
    async with session_factory() as db:
        rows = await db.execute(
            select(TeamRoom.id, TeamRoom.goal, TeamRoom.status)
            .where(TeamRoom.owner == owner, TeamRoom.project_id == project_id)
            .order_by(TeamRoom.created_at.desc())
            .limit(30)
        )
        return [{"id": key, "goal": goal[:100], "status": state} for key, goal, state in rows]


@router.post("")
async def start(project_id: str, payload: Start | DialogueStart, owner: Owner) -> dict[str, Any]:
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
        room = TeamRoom(
            project_id=project_id,
            owner=owner,
            request_id=str(payload.request_id),
            profiles=payload.lineup.profiles()
            if isinstance(payload, DialogueStart)
            else {"analyst": payload.analyst, "critic": payload.critic, "lead": payload.lead},
            revision=payload.revision,
            slot=1,
        )
        if payload.mode == "dialogue":
            room.status = "dialogue"
            room.events = [
                {
                    "kind": "dialogue",
                    "role": "system",
                    "seq": 1,
                    "round": 1,
                    "text": "Участники могут обращаться друг к другу.",
                }
            ]
        else:
            room.events = []
        if isinstance(payload, DialogueStart):
            room.events[0]["lineup"] = await freeze(db, room, payload.lineup)
        room.goal = sanitize(payload.goal, list(registry.models.values()))
        try:
            profiles = participants(registry, room)
            if payload.steps is not None and payload.steps != step_limit(room, profiles):
                raise TeamError("Лимит шагов изменился. Обновите страницу.")
        except TeamError as error:
            raise HTTPException(409, str(error)) from None
        db.add(room)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            previous = await db.scalar(
                select(TeamRoom).where(
                    TeamRoom.owner == owner, TeamRoom.request_id == str(payload.request_id)
                )
            )
            initial = (
                next((e for e in previous.events if "previous_profiles" in e), {})
                if previous
                else {}
            )
            if (
                previous
                and dialogue(previous) == dialogue(room)
                and (
                    not room.events
                    or previous.events[0].get("lineup") == room.events[0].get("lineup")
                )
                and (
                    previous.project_id,
                    previous.goal,
                    initial.get("previous_profiles", previous.profiles),
                    initial.get("previous_revision", previous.revision),
                )
                == (project_id, room.goal, room.profiles, room.revision)
            ):
                return await current(previous)
            raise HTTPException(409, "Обсуждение уже идёт или запрос изменился.") from None
        launch(room, profiles)
        return public(room)


@router.get("/{room_id}")
async def read(
    project_id: str, room_id: str, owner: Owner, after: int | None = None
) -> dict[str, Any]:
    # Ждём только уведомление. Сами сообщения всегда читаются из истории с проверкой прав.
    run = running.get(room_id)
    signal = run.changed if run else None
    room = await owned(project_id, owner, room_id)
    if room.slot and signal and room.version == after:
        try:
            async with asyncio.timeout(12):
                await signal.wait()
        except TimeoutError:
            pass
        async with session_factory() as db:
            if not await allowed(db, owner, project_id):
                raise HTTPException(404, "Доступ закрыт.")
        room = await owned(project_id, owner, room_id)
    return await current(room)


@router.post("/{room_id}/notes")
async def note(project_id: str, room_id: str, payload: Note, owner: Owner) -> dict[str, Any]:
    room = await owned(project_id, owner, room_id)
    if payload.to != "all" and payload.to not in room.profiles:
        raise HTTPException(422, "Участник не найден.")
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
    event = {
        "kind": "note",
        "to": payload.to,
        "role": "user",
        "request_id": str(payload.request_id),
        "text": sanitize(payload.text, list(registry.models.values())),
    }
    try:
        return public(await append(room_id, owner, event))
    except (Finished, TeamError):
        raise HTTPException(409, "Уточнение не принято. Обновите обсуждение.") from None


async def propose(room: TeamRoom, payload: Profiles | Lineup) -> dict[str, Any]:
    """Apply the proposal only to a detached snapshot, for validation and consent."""
    if isinstance(payload, Lineup):
        if not dialogue(room):
            raise HTTPException(409, "Свои роли доступны в свободном диалоге.")
        async with session_factory() as db:
            snapshot = await freeze(db, room, payload)
        room.profiles = payload.profiles()
        room.events = [*room.events, {"lineup": snapshot, "kind": "preview"}]
        return {"profiles": room.profiles, "lineup": snapshot}
    if lineup(room):
        raise HTTPException(409, "Укажите роли и участников диалога.")
    room.profiles = payload.model_dump()
    return {"profiles": room.profiles}


@router.post("/{room_id}/preview")
async def preview(
    project_id: str, room_id: str, payload: Profiles | Lineup, owner: Owner
) -> dict[str, Any]:
    """Check a proposed lineup on the detached snapshot. No writes or model calls."""
    room = await owned(project_id, owner, room_id)
    if room.slot is not None or round_of(room) >= MAX_ROUNDS:
        raise HTTPException(409, "Нельзя изменить состав. Обновите обсуждение.")
    await propose(room, payload)
    return await options(room)


@router.post("/{room_id}/continue")
async def continue_room(
    project_id: str, room_id: str, payload: Follow, owner: Owner
) -> dict[str, Any]:
    """A new round of the same discussion with explicitly confirmed recipients."""
    room = await owned(project_id, owner, room_id)
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
    text = sanitize(payload.text, list(registry.models.values()))
    replayed = await _replayed(
        room, "followup", str(payload.request_id), text, profiles=payload.profiles
    )
    if replayed is not None:
        return replayed
    change = await propose(room, payload.profiles) if payload.profiles else {}
    try:
        if payload.revision != registry.checksum:
            raise TeamError("Настройки моделей изменились. Обновите обсуждение.")
        team = participants(registry, room, revision=registry.checksum)
        if consent_key(team, room) != payload.consent:
            raise TeamError(
                "Адресаты изменились. Обновите обсуждение и подтвердите передачу ещё раз."
            )
        await append(
            room_id,
            owner,
            {
                "kind": "followup",
                **change,
                "role": "user",
                "request_id": str(payload.request_id),
                "text": text,
            },
            status="dialogue" if dialogue(room) else "parallel",
            resume=True,
            expected=room.version,
            revision=registry.checksum,
        )
    except InboxChanged:
        live = await owned(project_id, owner, room_id)
        replayed = await _replayed(
            live, "followup", str(payload.request_id), text, profiles=payload.profiles
        )
        if replayed is not None:
            return replayed
        raise HTTPException(409, "История изменилась. Обновите обсуждение.") from None
    except TeamError as error:
        raise HTTPException(409, str(error)) from None
    except Finished:
        raise HTTPException(409, "Обсуждение не продолжено. Обновите его.") from None
    room = await owned(project_id, owner, room_id)
    launch(room, team)
    return public(room)


@router.post("/{room_id}/ask")
async def ask(project_id: str, room_id: str, payload: Question, owner: Owner) -> dict[str, Any]:
    """One participant answers the user. The others are not called."""
    room = await owned(project_id, owner, room_id)
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
    text = sanitize(payload.text, list(registry.models.values()))
    if (
        replayed := await _replayed(room, "question", str(payload.request_id), text, payload.role)
    ) is not None:
        return replayed
    settled = room.status
    if payload.role not in room.profiles:
        raise HTTPException(422, "Участник не найден.")
    try:
        model = participant(registry, room, payload.role, revision=registry.checksum)
        if consent_key({payload.role: model}, room if lineup(room) else None) != payload.consent:
            raise TeamError(
                "Адресат изменился. Обновите обсуждение и подтвердите передачу ещё раз."
            )
        await append(
            room_id,
            owner,
            {
                "kind": "question",
                "role": "user",
                "to": payload.role,
                "request_id": str(payload.request_id),
                "text": text,
            },
            status="question",
            resume=True,
            expected=room.version,
        )
    except InboxChanged:
        live = await owned(project_id, owner, room_id)
        replayed = await _replayed(live, "question", str(payload.request_id), text, payload.role)
        if replayed is not None:
            return replayed
        raise HTTPException(409, "История изменилась. Обновите обсуждение.") from None
    except TeamError as error:
        raise HTTPException(409, str(error)) from None
    except Finished:
        raise HTTPException(409, "Вопрос не отправлен. Обновите обсуждение.") from None
    room = await owned(project_id, owner, room_id)
    launch_answer(room, payload.role, model, settled)
    return public(room)


@router.post("/{room_id}/stop")
async def stop(project_id: str, room_id: str, owner: Owner) -> dict[str, Any]:
    await owned(project_id, owner, room_id)
    run = running.get(room_id)
    try:
        room = await append(
            room_id,
            owner,
            {"kind": "stop", "role": "user", "text": "Обсуждение остановлено."},
            status="stopped",
            terminal=True,
        )
    except Finished:
        return await current(await owned(project_id, owner, room_id))
    if run:
        run.task.cancel()
    return await current(room)
