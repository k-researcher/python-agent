from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import attributes, selectinload
from sqlalchemy.sql.elements import ColumnElement

from agent import model_health, monitor
from agent.attachments import check_files, compose
from agent.auth import check_request
from agent.checkpoints import load_context_rows
from agent.config import Settings, get_settings
from agent.context_inference import ContextInference, ContextPreparationError, context_stats
from agent.database import get_db, session_factory
from agent.engine_access import check_engine_access
from agent.engine_adapters import EngineRegistry, configured_profiles
from agent.events import add_event, broker, emit_event, publish
from agent.message_tree import IDLE_STATUSES, append_message
from agent.model_overrides import lock_model_settings
from agent.model_registry import effective_registry, select_model
from agent.models import (
    Approval,
    ApprovalStatus,
    Event,
    KnowledgeDocument,
    Message,
    OutboundAudit,
    Project,
    Session,
    SessionRunOutcome,
    SessionStatus,
    ToolCall,
)
from agent.reasoning import validate_effort
from agent.run_admission import AdmissionSnapshot
from agent.runtime import TERMINAL_STATUSES, AgentSupervisor
from agent.schemas import (
    ApprovalDecision,
    ApprovalRead,
    ChatPreferences,
    EventRead,
    KnowledgeDocumentRead,
    MessageCreate,
    MessageRead,
    MonitorProgressRead,
    MonitorRowRead,
    OutboundAuditRead,
    ProjectCreate,
    ProjectRead,
    SessionBudgetRead,
    SessionCreate,
    SessionModelChange,
    SessionRead,
)
from agent.session_budget_store import (
    budget_block_reason,
    budget_limits,
    load_budget_usage,
    resolve_budget_limits,
)
from agent.session_service import apply_pending_mode, create_session_record
from agent.team_runtime import dialogue_limit, free_of_charge
from agent.usage_ledger import summarize_session_usage
from agent.workspace_service import WorkspaceAccessDenied, require_session_access


async def _personal_session_route(request: Request, db: AsyncSession = Depends(get_db)) -> None:
    session_id = request.path_params.get("session_id")
    if session_id:
        session = await db.get(Session, session_id)
        if session is not None:
            await _engine_access(db, session, request)


router = APIRouter(prefix="/api", dependencies=[Depends(_personal_session_route)])
settings: Settings = get_settings()
supervisor = AgentSupervisor(settings)
logger = logging.getLogger(__name__)


async def _session_read(db: AsyncSession, session: Session) -> SessionRead:
    """Build the API view of a session with its durable budget state."""
    limits = budget_limits(settings, session)
    usage = await load_budget_usage(db, session, datetime.now(UTC))
    state = session.budget_state or {}
    current = "run_generation" in state and (state.get("run_generation") or 0) == (
        session.run_generation or 0
    )
    budget = SessionBudgetRead(
        max_steps=limits.max_steps,
        max_tokens=limits.max_tokens,
        max_cost=str(limits.max_cost) if limits.max_cost is not None else None,
        deadline_seconds=limits.deadline_seconds,
        steps=usage.steps,
        known_tokens=usage.known_tokens,
        known_cost=str(usage.known_cost),
        has_unknown_tokens=usage.has_unknown_tokens,
        has_unknown_cost=usage.has_unknown_cost,
        started_at=usage.started_at,
        stop_reason=state.get("stop_reason") if current else None,
    )
    revision = (
        await db.scalar(select(func.max(Event.id)).where(Event.session_id == session.id)) or 0
    )
    outcome = await db.get(SessionRunOutcome, (session.id, session.run_generation or 0))
    return SessionRead(
        run_generation=session.run_generation or 0,
        revision=revision,
        error_code=outcome.reason if outcome is not None else None,
        id=session.id,
        project_id=session.project_id,
        parent_id=session.parent_id,
        mode=session.mode,
        llm_profile=session.llm_profile,
        engine_profile=session.engine_profile,
        engine_state=engine_view(session),
        configuration=dict(session.configuration or {}),
        title=session.title,
        status=session.status,
        error=session.error,
        archived=session.archived,
        created_at=session.created_at,
        updated_at=session.updated_at,
        budget=budget,
    )


async def _session_blocked(db: AsyncSession, session: Session, *, new_run: bool) -> str | None:
    """Return why the budget blocks this session, or None when it may proceed."""
    return await budget_block_reason(db, settings, session, datetime.now(UTC), new_run=new_run)


async def _check_session_model(db: AsyncSession, session: Session) -> None:
    if session.engine_profile is not None:
        return
    await lock_model_settings(db)
    models = await effective_registry(db, settings)
    if session.llm_profile not in models.models:
        raise HTTPException(
            409, "Модель сессии отключена или удалена. Включите её или создайте новую сессию."
        )


async def _engine_access(db: AsyncSession, session: Session, request: Request) -> None:
    if session.engine_profile is None:
        return
    try:
        await check_engine_access(
            db, settings, session, getattr(getattr(request, "state", None), "actor_user_id", None)
        )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc


def engine_view(session: Session) -> dict[str, Any] | None:
    if session.engine_profile is None:
        return None
    state = session.engine_state or {}
    registry = EngineRegistry(configured_profiles(settings))
    available = registry.available(session.engine_profile)
    return {
        "usage": state.get("usage"),
        "health": (state.get("health") or {"status": "unknown", "diagnostic": None})
        if available
        else {"status": "unavailable", "diagnostic": "engine недоступен"},
    }


async def _hidden_engines(db: AsyncSession, actor: str | None) -> list[str]:
    hidden = []
    for session in await db.scalars(select(Session).where(Session.engine_profile.is_not(None))):
        try:
            await check_engine_access(db, settings, session, actor)
        except PermissionError:
            hidden.append(session.id)
    return hidden


@router.get("/health")
async def health() -> dict[str, object]:
    """Public liveness probe; infrastructure details live behind auth in /ready."""
    return {"status": "ok", "service": "python-agent"}


@router.get("/ready")
async def ready() -> dict[str, object]:
    try:
        infrastructure = await supervisor.infrastructure_status()
    except Exception as exc:
        raise HTTPException(503, f"Infrastructure is unavailable: {exc}") from exc
    if settings.execution_mode == "redis" and not infrastructure.get("workers"):
        raise HTTPException(503, "No active agent workers")
    return {"status": "ready", **infrastructure}


@router.get("/config/public")
async def public_config(request: Request, db: AsyncSession = Depends(get_db)) -> dict[str, object]:
    models = await effective_registry(db, settings)
    default_model = models.models.get(models.default_id)
    profiles = configured_profiles(settings)
    registry = EngineRegistry(profiles)
    actor = getattr(request.state, "actor_user_id", None)
    return {
        "team_enabled": (
            settings.team_enabled
            and settings.execution_mode == "embedded"
            and bool(getattr(request.state, "auth_id", None))
        ),
        "engine_profiles": [
            {"id": name, "status": "available" if registry.available(name) else "unavailable"}
            for name, profile in profiles.items()
            if profile.enabled and actor and profile.operator_user_id == actor
        ],
        "llm_configured": default_model.configured if default_model else False,
        "llm_model": default_model.model if default_model else "",
        "knowledge_base_enabled": settings.knowledge_base_enabled,
        "network_tools_enabled": settings.allow_network_tools,
        "raw_llm_log": settings.raw_llm_log,
        "llm_destination": (urlsplit(default_model.base_url).hostname or "")
        if default_model
        else "",
        "network_allowlist": settings.network_allowlist,
        "database_connections": sorted(settings.database_connections),
        "ssh_connections": sorted(settings.ssh_connections),
        "context_window": default_model.context_window if default_model else None,
        "context_reserved_tokens": settings.context_reserved_tokens,
        "max_child_depth": settings.max_child_depth,
        # A model without a price cannot start while this money ceiling is set.
        "session_cost_limit": (
            str(settings.max_session_cost) if settings.max_session_cost is not None else None
        ),
        "api_auth_enabled": True,
        "execution_mode": settings.execution_mode,
        "default_llm_profile": models.default_id,
        "models_source": models.source,
        "models_checksum": models.checksum,
        "llm_profiles": [
            {
                "name": model.id,
                "model": model.model,
                "provider": model.provider_id,
                "kind": model.kind,
                "destination": urlsplit(model.base_url).hostname or "",
                **(
                    {
                        "team_dialogue_steps": dialogue_limit(model),
                        "team_free": free_of_charge(model),
                    }
                    if settings.team_enabled
                    else {}
                ),
                "configured": model.configured,
                "context_window": model.context_window,
                "max_tokens": model.max_tokens,
                "reasoning_efforts": model.reasoning.allowed_efforts,
                "default_reasoning_effort": model.reasoning.default_effort,
                # The last check: "ok", "failed" or None when the model is not checked.
                "available": model_health.health(
                    model.id, model.base_url, model.model, models.checksum
                ),
            }
            for model in models.models.values()
        ],
    }


@router.get("/projects", response_model=list[ProjectRead])
async def list_projects(db: AsyncSession = Depends(get_db)) -> list[Project]:
    return list((await db.execute(select(Project).order_by(Project.name))).scalars())


@router.post("/projects", response_model=ProjectRead, status_code=201)
async def create_project(payload: ProjectCreate, db: AsyncSession = Depends(get_db)) -> Project:
    try:
        root = Path(payload.root_path).expanduser().resolve(strict=True)
    except OSError as exc:
        raise HTTPException(400, "Project directory does not exist") from exc
    if not root.is_dir():
        raise HTTPException(400, "Project root must be a directory")

    existing = (
        await db.execute(select(Project).where(Project.root_path == str(root)))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(409, "Project directory is already registered")

    project = Project(name=payload.name, root_path=str(root))
    db.add(project)
    await db.commit()
    await db.refresh(project)
    await emit_event(db, "project.created", {"project_id": project.id})
    return project


@router.get("/sessions", response_model=list[SessionRead])
async def list_sessions(
    request: Request, archived: bool = Query(default=False), db: AsyncSession = Depends(get_db)
) -> list[SessionRead]:
    hidden = await _hidden_engines(db, getattr(request.state, "actor_user_id", None))
    query = (
        select(Session)
        .where(Session.archived == archived, Session.id.not_in(hidden))
        .order_by(Session.updated_at.desc())
    )
    sessions = list((await db.execute(query)).scalars())
    return [await _session_read(db, session) for session in sessions]


@router.get("/monitor/admission")
async def monitor_admission(
    response: Response, db: AsyncSession = Depends(get_db)
) -> AdmissionSnapshot | None:
    """Local execution permits and queue by profile. Distributed totals are unknown (null)."""
    response.headers["Cache-Control"] = "no-store"
    return await supervisor.admission_snapshot(db)


@router.get("/monitor", response_model=list[MonitorRowRead])
async def monitor_rows(
    request: Request, db: AsyncSession = Depends(get_db)
) -> list[MonitorRowRead]:
    """Agents that work or wait now, then the ones finished in the last half hour."""
    hidden = set(await _hidden_engines(db, getattr(request.state, "actor_user_id", None)))
    rows = [row for row in await monitor.collect(db, limit=None) if row.session_id not in hidden]
    result = []
    for row in rows:
        usage = await summarize_session_usage(db, row.session_id)
        result.append(
            MonitorRowRead(
                session_id=row.session_id,
                parent_id=row.parent_id,
                project_id=row.project_id,
                project=row.project,
                title=row.title,
                status=row.status,
                model=row.model,
                mode=row.mode,
                action_kind=row.action_kind,
                # A correction notice can contain rejected arguments. Only expose tool names.
                action_text=row.action_text if row.action_kind == "tool" else "",
                progress=MonitorProgressRead.model_validate(row.progress) if row.progress else None,
                duration_seconds=row.duration_seconds,
                idle_seconds=row.idle_seconds,
                cost=str(usage.known_cost),
                has_unknown_cost=usage.has_unknown_cost,
            )
        )
    return result


@router.post("/sessions", response_model=SessionRead, status_code=201)
async def create_session(
    payload: SessionCreate, request: Request, db: AsyncSession = Depends(get_db)
) -> SessionRead:
    project = await db.get(Project, payload.project_id)
    if project is None:
        raise HTTPException(404, "Project not found")

    if payload.budget is not None:
        try:
            resolve_budget_limits(settings, payload.budget)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    try:
        session = await create_session_record(
            db,
            settings,
            project,
            payload.prompt,
            payload.mode,
            attachments=payload.attachments,
            llm_profile=payload.llm_profile,
            engine_profile=payload.engine_profile,
            title=payload.title,
            actor_user_id=getattr(request.state, "actor_user_id", None),
            configuration={"depth": 0}
            | ({"reasoning_effort": payload.reasoning_effort} if payload.reasoning_effort else {}),
            budget=payload.budget,
        )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await emit_event(db, "session.created", {"status": session.status}, session.id)
    if payload.auto_start:
        if session.engine_profile is not None:
            await supervisor.start(
                session.id, actor_user_id=getattr(request.state, "actor_user_id", None)
            )
        else:
            await supervisor.start(session.id)
    return await _session_read(db, session)


@router.get("/sessions/{session_id}", response_model=SessionRead)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)) -> SessionRead:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return await _session_read(db, session)


@router.get("/sessions/{session_id}/children", response_model=list[SessionRead])
async def list_children(
    session_id: str, db: AsyncSession = Depends(get_db), request: Request = cast(Request, None)
) -> list[SessionRead]:
    if await db.get(Session, session_id) is None:
        raise HTTPException(404, "Session not found")
    hidden = await _hidden_engines(
        db, getattr(getattr(request, "state", None), "actor_user_id", None)
    )
    query = (
        select(Session)
        .where(Session.parent_id == session_id, Session.id.not_in(hidden))
        .order_by(Session.created_at)
    )
    sessions = list((await db.execute(query)).scalars())
    return [await _session_read(db, session) for session in sessions]


@router.get("/sessions/{session_id}/outbound-audit", response_model=list[OutboundAuditRead])
async def list_outbound_audit(
    session_id: str,
    limit: int = Query(default=200, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
) -> list[OutboundAudit]:
    if await db.get(Session, session_id) is None:
        raise HTTPException(404, "Session not found")
    query = (
        select(OutboundAudit)
        .where(OutboundAudit.session_id == session_id)
        .order_by(OutboundAudit.id.desc())
        .limit(limit)
    )
    return list((await db.execute(query)).scalars())


@router.get("/sessions/{session_id}/context")
async def session_context(session_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, object]:
    session = (
        await db.execute(select(Session).where(Session.id == session_id))
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.engine_profile is not None:
        return {"status": "unknown", "context_window": None}
    models = await effective_registry(db, settings)
    if session.llm_profile not in models.models:
        return {
            "status": "unknown",
            "context_window": None,
            "reason": "Модель отключена или удалена",
        }
    model = select_model(models, session.llm_profile)
    attributes.set_committed_value(session, "messages", await load_context_rows(db, session_id))
    decision = supervisor._reasoning_for(session, model)
    definitions = supervisor.registry.definitions(session.mode, model_ids=models.ids())
    await db.rollback()
    inference = ContextInference(
        session_id,
        settings.context_reserved_tokens,
        definitions,
        models,
        lambda candidate: supervisor._llm_for(models, candidate),
        lambda _candidate: decision,
    )
    try:
        result = await inference.prepare(model, decision, paid_summary=False)
    except ContextPreparationError as error:
        payload = context_stats(error.prepared, model)
        payload.update(fits=False, error=error.reason, summary_calls=0)
        return payload
    return context_stats(result, model)


@router.get("/sessions/{session_id}/messages", response_model=list[MessageRead])
async def list_messages(session_id: str, db: AsyncSession = Depends(get_db)) -> list[Message]:
    if await db.get(Session, session_id) is None:
        raise HTTPException(404, "Session not found")
    query = select(Message).where(Message.session_id == session_id).order_by(Message.id)
    return list((await db.execute(query)).scalars())


async def _claim_session_run(
    db: AsyncSession, session_id: str, *, allow_initial_pending: bool = False
) -> Session:
    eligible: ColumnElement[bool] = Session.status.in_(IDLE_STATUSES)
    if allow_initial_pending:
        eligible = or_(
            eligible,
            (Session.status == SessionStatus.pending.value) & (Session.run_generation == 0),
        )
    claimed = cast(
        CursorResult[Any],
        await db.execute(
            update(Session)
            .where(
                Session.id == session_id,
                eligible,
                or_(Session.owner_token.is_(None), Session.lease_until < datetime.now(UTC)),
            )
            .values(
                status=SessionStatus.pending.value,
                run_generation=Session.run_generation + 1,
                owner_token=None,
                lease_until=None,
                stop_requested=False,
                error=None,
            )
            .execution_options(synchronize_session=False)
        ),
    )
    if claimed.rowcount != 1:
        exists = await db.scalar(select(Session.id).where(Session.id == session_id))
        if exists is None:
            raise HTTPException(404, "Session not found")
        raise HTTPException(409, "The session is busy; wait until it finishes or stop it")
    session = await db.get(Session, session_id, populate_existing=True)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


async def _dispatch_session_run(
    db: AsyncSession, session_id: str, generation: int, *, actor_user_id: str | None = None
) -> bool:
    from agent.events import publish
    from agent.run_finish import finish_run

    try:
        record = await db.get(Session, session_id)
        if record is not None and record.engine_profile is not None:
            started = await supervisor.start(
                session_id,
                new_run=False,
                expected_generation=generation,
                actor_user_id=actor_user_id,
            )
        else:
            started = await supervisor.start(
                session_id, new_run=False, expected_generation=generation
            )
        if not started:
            state = (
                await db.execute(
                    select(Session.id).where(
                        Session.id == session_id,
                        Session.run_generation == generation,
                        Session.status == SessionStatus.pending.value,
                        Session.stop_requested.is_(False),
                    )
                )
            ).scalar_one_or_none()
            if state is not None:
                raise RuntimeError("Dispatch refused the current pending generation")
        return started
    except (Exception, asyncio.CancelledError) as exc:
        await db.rollback()
        pending = await finish_run(
            db,
            session_id,
            generation,
            "error",
            source="dispatch",
            error="The run could not be scheduled; start it again",
        )
        await db.commit()
        await publish(pending)
        logger.exception("Session %s: run dispatch failed", session_id)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise HTTPException(
            503, "The run could not be scheduled. Saved messages are kept; retry Start, not Send"
        ) from exc


@router.patch("/sessions/{session_id}/preferences", response_model=SessionRead)
async def change_chat_preferences(
    session_id: str, payload: ChatPreferences, request: Request, db: AsyncSession = Depends(get_db)
) -> SessionRead:
    """Сохранить настройки, не прерывая текущий ответ и выполнение инструментов."""
    from agent.session_inbox import lock_session

    if payload.mode is None and payload.reasoning_effort is None:
        raise HTTPException(422, "Выберите роль или уровень рассуждений.")
    if payload.reasoning_effort is not None:
        # При отправке сообщения настройки модели тоже блокируются раньше сессии.
        await lock_model_settings(db)
    session = await lock_session(db, session_id)
    if session is None:
        raise HTTPException(404, "Сессия не найдена.")
    if session.engine_profile is not None:
        raise HTTPException(409, "Параметры внешнего агента задаются при создании чата.")
    project = await db.get(Project, session.project_id)
    if project is None:
        raise HTTPException(404, "Проект не найден.")
    if project.workspace_id is not None:
        try:
            await require_session_access(db, request.state.actor_user_id, session.id, control=True)
        except WorkspaceAccessDenied as exc:
            raise HTTPException(403, "Нет прав на изменение параметров чата.") from exc

    config = dict(session.configuration or {})
    if payload.reasoning_effort is not None:
        models = await effective_registry(db, settings)
        if session.llm_profile not in models.models:
            raise HTTPException(409, "Модель недоступна. Выберите другую модель.")
        model = select_model(models, session.llm_profile)
        try:
            validate_effort(model, payload.reasoning_effort)
        except ValueError as exc:
            raise HTTPException(422, "Этот уровень рассуждений недоступен для модели.") from exc
        config["reasoning_effort"] = payload.reasoning_effort
        config["reasoning_generation"] = session.run_generation

    if payload.mode is not None:
        if session.parent_id is not None:
            raise HTTPException(409, "Роль дочернего агента задаётся при запуске.")
        if payload.mode == session.mode:
            config.pop("pending_mode", None)
        else:
            if not (settings.prompts_dir / f"{payload.mode}.md").is_file():
                raise HTTPException(409, "Нет инструкций для этой роли.")
            config["pending_mode"] = payload.mode
    session.configuration = config
    if config.get("pending_mode") and session.status in _INACTIVE:
        pending = await db.scalar(
            select(ToolCall.id)
            .where(
                ToolCall.session_id == session.id,
                ToolCall.status.in_(("pending", "running", "awaiting_confirmation")),
            )
            .limit(1)
        )
        if pending is None:
            try:
                await apply_pending_mode(db, settings, session, project)
            except (OSError, ValueError) as exc:
                raise HTTPException(409, "Не удалось загрузить инструкции роли.") from exc
    event = await add_event(db, "session.preferences_changed", {}, session_id)
    await db.commit()
    await publish([event])
    await db.refresh(session)
    return await _session_read(db, session)


@router.post("/sessions/{session_id}/messages", response_model=MessageRead, status_code=201)
async def add_message(
    session_id: str,
    payload: MessageCreate,
    db: AsyncSession = Depends(get_db),
    request: Request = cast(Request, None),
) -> Message:
    from sqlalchemy.exc import DBAPIError

    from agent.session_inbox import deliver, lock_session, retryable, validate_text

    validate_text(payload.content, bounded=False)
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    await _engine_access(db, session, request)
    await _check_session_model(db, session)
    if payload.attachments:
        window = None
        if session.engine_profile is None:
            registry = await effective_registry(db, settings)
            window = select_model(registry, session.llm_profile, strict=False).context_window
        try:
            check_files(payload.attachments, window)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    content, attachments = compose(payload.content, payload.attachments)
    for attempt in range(3):
        try:
            await lock_session(db, session_id)
            break
        except DBAPIError as error:
            await db.rollback()
            if not retryable(error) or attempt == 2:
                raise
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    reason = await _session_blocked(db, session, new_run=True)
    if reason is not None:
        raise HTTPException(409, f"The session budget is exhausted: {reason}")
    session = await _claim_session_run(db, session_id, allow_initial_pending=True)

    if payload.reasoning_effort is not None and session.engine_profile is None:
        model = select_model(
            await effective_registry(db, settings), session.llm_profile, strict=False
        )
        try:
            validate_effort(model, payload.reasoning_effort)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    _, inbox_events = await deliver(db, session.id, human=True)
    await db.execute(update(Session).where(Session.id == session.id).values(inbox_hop=0))
    message = await append_message(
        db,
        session.id,
        role="user",
        content=content,
        reasoning_effort=payload.reasoning_effort,
        attachments=attachments,
    )
    event = Event(
        session_id=session.id,
        type="message.created",
        payload={"role": "user", "message_id": message.id, "generation": session.run_generation},
    )
    db.add(event)
    await db.flush()
    await db.commit()
    await publish(inbox_events)
    await _dispatch_session_run(
        db,
        session.id,
        session.run_generation,
        actor_user_id=getattr(getattr(request, "state", None), "actor_user_id", None),
    )
    try:
        await broker.broadcast(
            {
                "id": event.id,
                "session_id": event.session_id,
                "type": event.type,
                "payload": event.payload,
                "created_at": event.created_at.isoformat(),
            }
        )
    except Exception:
        logger.exception("Session %s: message event publication failed", session.id)
    return message


@router.post("/sessions/{session_id}/start", status_code=202)
async def start_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    request: Request = cast(Request, None),
) -> dict[str, bool]:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    await _engine_access(db, session, request)
    await _check_session_model(db, session)
    reason = await _session_blocked(db, session, new_run=True)
    if reason is not None:
        raise HTTPException(409, f"The session budget is exhausted: {reason}")
    session = await _claim_session_run(db, session_id, allow_initial_pending=True)
    await db.commit()
    return {
        "started": await _dispatch_session_run(
            db,
            session.id,
            session.run_generation,
            actor_user_id=getattr(getattr(request, "state", None), "actor_user_id", None),
        )
    }


@router.post("/sessions/{session_id}/stop")
async def stop_session(session_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, bool]:
    if await db.get(Session, session_id) is None:
        raise HTTPException(404, "Session not found")
    await supervisor.stop(session_id)
    return {"stopped": True}


@router.post("/sessions/{session_id}/archive")
async def archive_session(session_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, bool]:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.status not in TERMINAL_STATUSES | {SessionStatus.interrupted.value}:
        raise HTTPException(409, "Only inactive sessions can be archived")
    session.archived = True
    await db.commit()
    await emit_event(db, "session.archived", {}, session.id)
    return {"archived": True}


@router.post("/sessions/{session_id}/unarchive")
async def unarchive_session(session_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, bool]:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    session.archived = False
    await db.commit()
    await emit_event(db, "session.unarchived", {}, session.id)
    return {"archived": False}


@router.post("/sessions/{session_id}/model", response_model=SessionRead)
async def change_session_model(
    session_id: str, payload: SessionModelChange, db: AsyncSession = Depends(get_db)
) -> SessionRead:
    """Move an inactive session to another model; the next run uses it."""
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.engine_profile is not None:
        raise HTTPException(409, "Модель внешнего агента сменить нельзя.")
    # The lock keeps the model from being removed while the session moves to it.
    await lock_model_settings(db)
    if payload.llm_profile not in (await effective_registry(db, settings)).models:
        raise HTTPException(422, "Модель недоступна. Выберите включённую модель.")
    previous = session.llm_profile
    if previous == payload.llm_profile:
        await db.rollback()
        await db.refresh(session)
        return await _session_read(db, session)
    result = cast(
        CursorResult[Any],
        await db.execute(
            update(Session)
            .where(Session.id == session_id, Session.status.in_(_INACTIVE))
            .values(llm_profile=payload.llm_profile)
            .execution_options(synchronize_session=False)
        ),
    )
    if result.rowcount != 1:
        await db.rollback()
        raise HTTPException(409, "Остановите сессию, чтобы сменить модель.")
    pending = await add_event(
        db,
        "session.model_changed",
        {"llm_profile": payload.llm_profile, "previous": previous},
        session_id,
    )
    await db.commit()
    await publish([pending])
    await db.refresh(session)
    return await _session_read(db, session)


_INACTIVE = TERMINAL_STATUSES | {SessionStatus.interrupted.value}


async def _subtree(db: AsyncSession, root_id: str) -> list[Session]:
    """Return a session and all its descendants, parents before children."""
    rows = list(await db.scalars(select(Session).where(Session.id == root_id)))
    frontier = [root_id]
    while frontier:
        children = list(await db.scalars(select(Session).where(Session.parent_id.in_(frontier))))
        rows.extend(children)
        frontier = [row.id for row in children]
    return rows


async def _remove_sessions(db: AsyncSession, rows: list[Session]) -> list[dict[str, Any]]:
    """Delete inactive sessions with their history in the open transaction.

    Only rows that are still inactive are deleted. When a run starts or a child
    appears after the check, the transaction is rolled back and the caller gets 409.
    Returns the deletion messages to broadcast after the commit.
    """
    ids = [row.id for row in rows]
    messages: list[dict[str, Any]] = [
        {
            "type": "session.deleted",
            "session_id": row.id,
            "payload": {},
            **({"_engine_actor_user_id": row.created_by_user_id} if row.engine_profile else {}),
        }
        for row in rows
    ]
    try:
        result = cast(
            CursorResult[Any],
            await db.execute(
                delete(Session).where(Session.id.in_(ids), Session.status.in_(_INACTIVE))
            ),
        )
        changed = result.rowcount != len(ids)
    except IntegrityError:
        changed = True
    if changed:
        await db.rollback()
        raise HTTPException(409, "Сессии изменились во время удаления. Повторите.")
    return messages


async def _check_deletable(
    db: AsyncSession, rows: list[Session], request: Request, active_message: str
) -> None:
    actor = getattr(getattr(request, "state", None), "actor_user_id", None)
    for row in rows:
        if row.status not in _INACTIVE:
            raise HTTPException(409, active_message)
        try:
            await check_engine_access(db, settings, row, actor)
        except PermissionError:
            raise HTTPException(409, "Среди сессий есть недоступные вам.") from None


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    request: Request,
    with_children: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
) -> None:
    rows = await _subtree(db, session_id)
    if not rows:
        raise HTTPException(404, "Session not found")
    if rows[0].status not in _INACTIVE:
        raise HTTPException(409, "Stop the session before deleting it")
    if len(rows) > 1 and not with_children:
        raise HTTPException(409, "Delete or archive child sessions first")
    await _check_deletable(db, rows, request, "Остановите дочерние сессии перед удалением.")
    messages = await _remove_sessions(db, rows)
    await db.commit()
    for message in messages:
        await broker.broadcast(message)


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(
    project_id: str,
    request: Request,
    name: str = Query(),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a project with its sessions and history. Files on disk stay untouched."""
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, "Project not found")
    if project.workspace_id is not None:
        raise HTTPException(409, "Удаление проектов рабочего пространства пока не поддерживается.")
    if name != project.name:
        raise HTTPException(409, "Имя проекта введено неверно.")
    rows = list(await db.scalars(select(Session).where(Session.project_id == project_id)))
    await _check_deletable(db, rows, request, "Остановите все сессии проекта перед удалением.")
    messages = await _remove_sessions(db, rows) if rows else []
    try:
        await db.execute(delete(Project).where(Project.id == project_id))
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "В проекте появились новые сессии. Повторите.") from None
    pending = await add_event(db, "project.deleted", {"project_id": project_id})
    await db.commit()
    for message in messages:
        await broker.broadcast(message)
    await publish([pending])


@router.get("/sessions/{session_id}/approvals", response_model=list[ApprovalRead])
async def list_approvals(
    session_id: str, pending_only: bool = True, db: AsyncSession = Depends(get_db)
) -> list[ApprovalRead]:
    query = (
        select(Approval)
        .join(ToolCall)
        .where(ToolCall.session_id == session_id)
        .options(selectinload(Approval.tool_call))
        .order_by(Approval.created_at)
    )
    if pending_only:
        query = query.where(Approval.status == ApprovalStatus.pending.value)
    approvals = list((await db.execute(query)).scalars())
    return [
        ApprovalRead(
            id=item.id,
            tool_call_id=item.tool_call_id,
            tool_name=item.tool_call.name,
            arguments=item.tool_call.arguments,
            risk_level=item.tool_call.risk_level,
            status=item.status,
            comment=item.comment,
            created_at=item.created_at,
            generation=item.generation,
            executor=item.executor,
            scope=cast(Literal["request", "turn"], item.scope),
            request_id=item.tool_call.native_request_id,
            expires_at=item.expires_at,
        )
        for item in approvals
    ]


@router.post("/approvals/{approval_id}")
async def resolve_approval(
    approval_id: str,
    payload: ApprovalDecision,
    db: AsyncSession = Depends(get_db),
    request: Request = cast(Request, None),
) -> dict[str, str]:
    session = (
        await db.execute(
            select(Session)
            .join(ToolCall, ToolCall.session_id == Session.id)
            .join(Approval, Approval.tool_call_id == ToolCall.id)
            .where(Approval.id == approval_id)
        )
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(404, "Approval not found")
    await _engine_access(db, session, request)
    if session.engine_profile is None and payload.decision == "approve":
        from agent.autonomy import current_policy
        from agent.autonomy_api import owner

        rules = await current_policy(db, session)
        if rules.enabled:
            await owner(db, request, session.project_id)
    # Approval budget checks run under the session lock with the decision.
    try:
        session_id = await supervisor.resolve_approval(
            approval_id,
            payload.decision,
            payload.comment,
            actor_user_id=getattr(request.state, "actor_user_id", None),
            generation=payload.generation,
            executor=payload.executor,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"session_id": session_id, "decision": payload.decision}


@router.get("/events", response_model=list[EventRead])
async def list_events(
    request: Request,
    after_id: int = 0,
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[Event]:
    hidden = await _hidden_engines(db, getattr(request.state, "actor_user_id", None))
    query = (
        select(Event)
        .where(
            Event.id > after_id, or_(Event.session_id.is_(None), Event.session_id.not_in(hidden))
        )
        .order_by(Event.id)
        .limit(limit)
    )
    return list((await db.execute(query)).scalars())


@router.get("/knowledge", response_model=list[KnowledgeDocumentRead])
async def list_knowledge(
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[KnowledgeDocument]:
    if not settings.knowledge_base_enabled:
        raise HTTPException(404, "Knowledge base is disabled")
    query = select(KnowledgeDocument).order_by(KnowledgeDocument.updated_at.desc()).limit(limit)
    return list((await db.execute(query)).scalars())


WS_AUTH_RECHECK_SECONDS = 5
WS_HEARTBEAT_SECONDS = 25


async def _websocket_allowed(websocket: WebSocket) -> bool:
    async with session_factory() as db:
        check = await check_request(
            db, settings, websocket.headers, websocket.cookies, "GET", require_origin=True
        )
    return check.ok


async def _websocket_event_visible(
    websocket: WebSocket, event: dict[str, Any], cache: dict[str, bool]
) -> bool:
    """``cache`` holds per-connection answers for existing sessions; the caller clears it
    at each auth recheck, so a changed profile or operator takes effect within that period."""
    session_id = event.get("session_id")
    if not session_id:
        return True
    if "_engine_actor_user_id" not in event and session_id in cache:
        return cache[session_id]
    async with session_factory() as db:
        session = await db.get(Session, session_id)
        if "_engine_actor_user_id" not in event:
            if session is None:
                # Queued payloads cannot regain public visibility after deletion.
                return event.get("type") == "session.deleted"
            if session.engine_profile is None:
                cache[session_id] = True
                return True
        check = await check_request(
            db, settings, websocket.headers, websocket.cookies, "GET", require_origin=True
        )
        if not check.ok:
            return False
        actor = check.auth.user_id if check.auth else None
        if "_engine_actor_user_id" in event:
            return actor is not None and actor == event["_engine_actor_user_id"]
        assert session is not None
        try:
            await check_engine_access(
                db, settings, session, check.auth.user_id if check.auth else None
            )
        except PermissionError:
            cache[session_id] = False
            return False
    cache[session_id] = True
    return True


async def websocket_endpoint(websocket: WebSocket) -> None:
    # Host, Origin and the session cookie are verified before the handshake is accepted.
    if not await _websocket_allowed(websocket):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    await websocket.send_json({"type": "connected", "payload": {"service": "python-agent"}})
    loop = asyncio.get_running_loop()
    last_sent = last_checked = loop.time()
    visible: dict[str, bool] = {}
    try:
        async with broker.subscribe() as queue:
            while True:
                # Check the session on a clock, so a steady flow of events cannot skip it.
                if loop.time() - last_checked >= WS_AUTH_RECHECK_SECONDS:
                    if not await _websocket_allowed(websocket):
                        await websocket.close(code=4401, reason="Session expired or revoked")
                        return
                    last_checked = loop.time()
                    visible.clear()
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=WS_AUTH_RECHECK_SECONDS)
                    if not await _websocket_event_visible(websocket, event, visible):
                        continue
                    await websocket.send_json(
                        {
                            key: value
                            for key, value in event.items()
                            if key != "_engine_actor_user_id"
                        }
                    )
                    last_sent = loop.time()
                except TimeoutError:
                    if loop.time() - last_sent >= WS_HEARTBEAT_SECONDS:
                        await websocket.send_json({"type": "heartbeat", "payload": {}})
                        last_sent = loop.time()
    except WebSocketDisconnect:
        return


async def _snapshot_stamp(db: AsyncSession, session_id: str) -> tuple[int, int]:
    row = await db.execute(
        select(Session.run_generation).where(Session.id == session_id).with_for_update()
    )
    generation = row.scalar_one_or_none()
    if generation is None:
        raise HTTPException(404, "Session not found")
    revision = (
        await db.scalar(select(func.max(Event.id)).where(Event.session_id == session_id)) or 0
    )
    return generation, revision


@router.get("/sessions/{session_id}/snapshot/{resource}")
async def session_snapshot(
    session_id: str,
    resource: str,
    db: AsyncSession = Depends(get_db),
    request: Request = cast(Request, None),
) -> dict[str, Any]:
    """Versioned resource for an atomic client reload.

    The session lock serializes fenced writes with the read. Context preparation uses
    its own transactions, so check the watermark again and reject a changed snapshot.
    """
    before = await _snapshot_stamp(db, session_id)
    if resource == "session":
        data: Any = await get_session(session_id, db)
    elif resource == "messages":
        data = await list_messages(session_id, db)
    elif resource == "approvals":
        data = await list_approvals(session_id, pending_only=False, db=db)
    elif resource == "children":
        data = await list_children(session_id, db, request)
    elif resource == "audit":
        data = await list_outbound_audit(session_id, limit=200, db=db)
    elif resource == "context":
        data = await session_context(session_id, db)
    else:
        raise HTTPException(404, "Unknown session resource")
    # Materialize ORM data while this read still owns its transaction.
    if resource == "messages":
        data = [MessageRead.model_validate(item) for item in data]
    elif resource == "audit":
        data = [OutboundAuditRead.model_validate(item) for item in data]
    completed_streams: list[dict[str, Any]] = []
    if resource == "messages":
        payloads = await db.scalars(
            select(Event.payload).where(
                Event.session_id == session_id,
                Event.type == "message.created",
                Event.id <= before[1],
            )
        )
        for payload in payloads:
            if (
                payload.get("role") == "assistant"
                and type(payload.get("generation")) is int
                and payload["generation"] >= 0
                and type(payload.get("stream_no")) is int
                and payload["stream_no"] > 0
                and isinstance(payload.get("stream_id"), str)
                and payload["stream_id"]
            ):
                completed_streams.append(
                    {key: payload[key] for key in ("generation", "stream_no", "stream_id")}
                )
    after = await _snapshot_stamp(db, session_id)
    return {
        "data": data,
        "run_generation": before[0],
        "revision": before[1],
        "consistent": before == after,
        "completed_streams": completed_streams,
    }
