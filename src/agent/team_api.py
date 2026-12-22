"""Доступ к личным обсуждениям через действующий вход в браузере."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from agent.attachments import check_files, compose
from agent.database import session_factory
from agent.model_config import ResolvedModel
from agent.model_registry import effective_registry
from agent.models import Project, TeamRoom
from agent.schemas import AttachmentIn
from agent.team_attachments import Upload, preview_upload
from agent.team_dialogue import dialogue
from agent.team_materials import Excerpt, Selection, collect, directory, evidence, masked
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
    apply_reviewed,
    backups,
    consent_key,
    launch,
    launch_answer,
    participant,
    participants,
    resume_stage,
    running,
    settings,
    spent_steps,
    step_limit,
)
from agent.tools.base import ToolContext, ToolError
from agent.tools.web_fetch import WebFetchTool


async def access(request: Request, project_id: str, response: Response) -> str:
    response.headers["Cache-Control"] = "no-store"
    owner = getattr(request.state, "auth_id", None)
    async with session_factory() as db:
        if not isinstance(owner, str) or not await allowed(db, owner, project_id):
            raise HTTPException(404, "Обсуждения недоступны для этого проекта.")
    return owner


Owner = Annotated[str, Depends(access)]
router = APIRouter(prefix="/api/projects/{project_id}/team")


@router.post("/materials")
async def materials(project_id: str, payload: Selection, owner: Owner) -> list[Excerpt]:
    async with session_factory() as db:
        project = await db.get(Project, project_id)
        if not project:
            raise HTTPException(404, "Проект недоступен.")
        models = list((await effective_registry(db, settings)).models.values())
        root = Path(project.root_path)
    try:
        result = await asyncio.to_thread(collect, root, payload, models)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(409, "Каталог проекта недоступен. Проверьте путь.") from None
    async with session_factory() as db:
        if not await allowed(db, owner, project_id):
            raise HTTPException(404, "Проект недоступен.")
    return result


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str = Field(min_length=1, max_length=2048)


@router.post("/directory")
async def folder(project_id: str, payload: Source, owner: Owner) -> dict[str, str]:
    try:
        root = await asyncio.to_thread(directory, payload.value)
    except (ValueError, OSError, RuntimeError):
        raise HTTPException(
            422, "Укажите доступную папку по абсолютному пути без символьных ссылок."
        ) from None
    return {"path": str(root)}


@router.post("/link")
async def link(project_id: str, payload: Source, owner: Owner) -> dict[str, str]:
    async with session_factory() as db:
        models = list((await effective_registry(db, settings)).models.values())
        project = await db.get(Project, project_id)
        if project is None:
            raise HTTPException(404, "Проект недоступен.")
    try:
        url = urlsplit(payload.value)
        if (
            url.username is not None
            or url.password is not None
            or not url.hostname
            or url.scheme not in {"http", "https"}
            or masked(payload.value, models) != payload.value
        ):
            raise ValueError
        if not settings.allow_network_tools:
            return {
                "name": url.hostname[:200],
                "kind": "Только адрес · сеть выключена",
                "text": url._replace(query="", fragment="").geturl(),
            }
        context = ToolContext(session_id=project_id, project_root=Path(project.root_path))
        async with asyncio.timeout(20):
            page = await WebFetchTool(settings).execute(
                context, {"url": payload.value, "max_chars": 30000}
            )
        if not 200 <= page["status"] < 300 or not page["markdown"].strip():
            raise ValueError
        return {
            "name": url.hostname[:200],
            "kind": "Страница" + (" · фрагмент" if page["truncated"] else ""),
            "text": masked(
                url._replace(query="", fragment="").geturl() + "\n" + page["markdown"], models
            ),
        }
    except (ValueError, ToolError, httpx.HTTPError, TimeoutError, OSError):
        raise HTTPException(
            422, "Не удалось прочитать страницу. Проверьте адрес и сетевые разрешения."
        ) from None


@router.post("/attachment")
async def attachment(project_id: str, payload: Upload, owner: Owner) -> dict[str, str]:
    async with session_factory() as db:
        models = list((await effective_registry(db, settings)).models.values())
    try:
        return await asyncio.to_thread(preview_upload, payload, models)
    except ValueError:
        raise HTTPException(422, "Файл пуст, защищён или превышает 10 МБ.") from None


def with_files(text: str, files: list[AttachmentIn], models: list[ResolvedModel]) -> str:
    try:
        check_files(files, 64000)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return sanitize(compose(text, files)[0], models)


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


class WithFiles(Command):
    attachments: list[AttachmentIn] = Field(default_factory=list, max_length=10)


ItemPath = Annotated[str, Field(min_length=1, max_length=2048)]


Access = Literal["read", "review", "auto"]


class Recovery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    minutes: int | None = Field(default=None, ge=1, le=10080)
    retries: int = Field(default=2, ge=0, le=3)
    fallback: dict[str, str] = Field(default_factory=dict)
    allow_fallback: bool = False


class StartBase(WithFiles):
    recovery: Recovery | None = None
    unlimited: bool = False
    project_context: bool = False
    project_access: Access = "read"
    directory_access: list[Access] = Field(default_factory=list, max_length=10)
    copy_access: list[Access] = Field(default_factory=list, max_length=10)
    directories: list[ItemPath] = Field(default_factory=list, max_length=10)
    goal: str = Field(min_length=1, max_length=4000)
    revision: str = Field(min_length=1, max_length=128)
    steps: int | None = Field(default=None, ge=1)
    share: Literal[True]


class Start(StartBase, Profiles):
    mode: Literal["structured", "dialogue"] = "structured"


class DialogueStart(StartBase):
    mode: Literal["dialogue"]
    lineup: Lineup


class Consent(WithFiles):
    """A new run of an existing room: the user agrees once more to the destinations."""

    text: str = Field(min_length=1, max_length=4000)
    share: Literal[True]
    consent: str = Field(min_length=16, max_length=16)


class Retry(Command):
    consent: str = Field(min_length=16, max_length=16)
    share: Literal[True]


class Follow(Consent):
    revision: str = Field(min_length=1, max_length=128)
    profiles: Profiles | Lineup | None = None


class Question(Consent):
    role: str = Field(min_length=1, max_length=32)
    text: str = Field(min_length=1, max_length=2000)


class Note(WithFiles):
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
        event = {
            k: v
            for k, v in event.items()
            if k not in {"lineup", "materials", "roots", "copies", "fallback_revision"}
        }
        if "patches" in event:
            event["patches"] = [
                {k: v for k, v in patch.items() if k not in {"change", "version"}}
                for patch in event["patches"]
            ]
        titles = names[event.get("round", 1)]
        if event["role"] in titles:
            event["title"] = titles[event["role"]]
        if event.get("to") in titles:
            event["recipient"] = titles[event["to"]]
        if event["role"] in profiles:
            event.setdefault("profile", profiles[event["role"]])
        events.append(event)
        profiles = event.get("previous_profiles", profiles)
    return {
        "id": room.id,
        "goal": room.goal,
        "access": room.events[0].get("access", []) if room.events else [],
        "copy_access": [item["access"] for item in room.events[0].get("copies", [])]
        if room.events
        else [],
        "project_context": bool(room.events and room.events[0].get("roots", [""])[0]),
        "directories": room.events[0].get("roots", [])[1:] if room.events else [],
        "sources": [
            e["path"]
            for e in next(
                (event["materials"] for event in reversed(room.events) if "materials" in event), []
            )
        ],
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
    can_retry = (
        room.status in {"error", "interrupted"}
        and steps is not None
        and room.revision == registry.checksum
        and spent_steps(room) < steps
        and not any(e.get("kind") == "question" for e in room.events[-1:])
    )
    unlimited = steps is not None and math.isinf(steps)
    return {
        "consent": consent,
        "issues": issues,
        "steps": None if unlimited else steps,
        "unlimited": unlimited,
        "can_retry": can_retry,
    }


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
        models = list(registry.models.values())
        room.goal = with_files(payload.goal, payload.attachments, models)
        if (
            payload.project_context
            or payload.directories
            or payload.recovery
            or payload.unlimited
            or payload.copy_access
        ):
            if (
                payload.directory_access
                and len(payload.directory_access) != len(payload.directories)
            ) or (payload.copy_access and len(payload.copy_access) != len(payload.attachments)):
                raise HTTPException(422, "Проверьте режимы доступа.")

            project = await db.get(Project, project_id)
            if not project:
                raise HTTPException(404, "Проект недоступен.")
            try:
                roots = [project.root_path if payload.project_context else ""]
                for item in payload.directories:
                    path = str(await asyncio.to_thread(directory, item))
                    if path in roots:
                        raise HTTPException(422, "Эта папка уже подключена.")
                    roots.append(path)
                snippets = await asyncio.to_thread(
                    evidence, roots, Selection(goal=payload.goal), models
                )
            except (OSError, RuntimeError, ValueError):
                raise HTTPException(422, "Проверьте доступность и пути к папкам.") from None
            if not room.events:
                room.events = [
                    {
                        "seq": 1,
                        "round": 1,
                        "kind": "materials",
                        "role": "system",
                        "text": "Подключены папки для чтения.",
                    }
                ]
            scope = room.events[0]
            if payload.recovery:
                if payload.recovery.fallback and not payload.recovery.allow_fallback:
                    raise HTTPException(
                        422, "Подтвердите передачу материалов резервным участникам."
                    )
                scope["recovery"] = payload.recovery.model_dump()
                if payload.recovery.fallback:
                    scope["fallback_revision"] = registry.checksum
            modes = [
                payload.project_access if payload.project_context else "read",
                *(payload.directory_access or ["read"] * len(payload.directories)),
            ]
            scope.update(
                roots=roots if any(roots) else [],
                materials=snippets,
                unlimited=payload.unlimited,
                access=modes,
                copies=[
                    dict(name=f.name, text=masked(f.text, models), access=mode)
                    for f, mode in zip(
                        payload.attachments,
                        payload.copy_access or ["read"] * len(payload.attachments),
                        strict=True,
                    )
                ],
            )
            if not any(roots):
                scope.pop("roots")
                if scope["kind"] == "materials":
                    scope["text"] = "Настройки обсуждения сохранены."
        try:
            profiles = participants(registry, room)
            backups(registry, room, profiles)
            if payload.unlimited != math.isinf(step_limit(room, profiles)) or (
                payload.steps is not None and payload.steps != step_limit(room, profiles)
            ):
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
                and all(
                    (previous.events or [{}])[0].get(k) == (room.events or [{}])[0].get(k)
                    for k in ("roots", "copies", "access", "unlimited", "recovery")
                )
                and (
                    not room.events
                    or (previous.events or [{}])[0].get("lineup") == room.events[0].get("lineup")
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
        "text": with_files(payload.text, payload.attachments, list(registry.models.values())),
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
    text = with_files(payload.text, payload.attachments, list(registry.models.values()))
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
        roots = (room.events or [{}])[0].get("roots")
        if roots:
            async with session_factory() as db:
                project = await db.get(Project, project_id)
                if not project or (roots[0] and project.root_path != roots[0]):
                    raise TeamError("Папка проекта изменилась. Начните новое обсуждение.")
            try:
                query = (room.goal.split("<attachment ", 1)[0] + " " + payload.text)[-4000:]
                change["materials"] = await asyncio.to_thread(
                    evidence, roots, Selection(goal=query), list(registry.models.values())
                )
            except (ValueError, OSError, RuntimeError):
                raise TeamError("Проверьте доступ к подключённым папкам.") from None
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


class Apply(Command):
    version: int = Field(ge=1)
    draft: int = Field(ge=1)
    index: int = Field(ge=0, le=9)


@router.post("/{room_id}/apply")
async def apply(project_id: str, room_id: str, payload: Apply, owner: Owner) -> dict[str, Any]:
    room = await owned(project_id, owner, room_id)
    try:
        if room.version != payload.version:
            raise Finished
        await apply_reviewed(room, payload.draft, payload.index)
    except (Finished, TeamError):
        raise HTTPException(409, "Правка недоступна. Обновите обсуждение.") from None
    return await current(await owned(project_id, owner, room_id))


@router.post("/{room_id}/retry")
async def retry(project_id: str, room_id: str, payload: Retry, owner: Owner) -> dict[str, Any]:
    room = await owned(project_id, owner, room_id)
    request_id = str(payload.request_id)
    if any(e["kind"] == "resume" and e.get("request_id") == request_id for e in room.events):
        return await current(room)
    try:
        async with session_factory() as db:
            team = participants(await effective_registry(db, settings), room)
        if (
            room.status not in {"error", "interrupted"}
            or spent_steps(room) >= step_limit(room, team)
            or consent_key(team, room) != payload.consent
            or (room.events and room.events[-1]["kind"] == "question")
        ):
            raise TeamError("Повтор недоступен. Обновите обсуждение.")
        await append(
            room.id,
            owner,
            {"role": "user", "kind": "resume", "text": "Повторить шаг", "request_id": request_id},
            status=resume_stage(room),
            resume=True,
            expected=room.version,
        )
    except (Finished, InboxChanged, TeamError) as exc:
        raise HTTPException(409, str(exc) or "Обновите обсуждение.") from None
    room = await owned(project_id, owner, room_id)
    launch(room, team)
    return public(room)


@router.post("/{room_id}/ask")
async def ask(project_id: str, room_id: str, payload: Question, owner: Owner) -> dict[str, Any]:
    """One participant answers the user. The others are not called."""
    room = await owned(project_id, owner, room_id)
    async with session_factory() as db:
        registry = await effective_registry(db, settings)
    text = with_files(payload.text, payload.attachments, list(registry.models.values()))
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
