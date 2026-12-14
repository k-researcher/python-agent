"""Only the owner can change a project's execution rules."""

from __future__ import annotations

from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.autonomy import Rules
from agent.database import get_db
from agent.events import emit_event
from agent.models import Project, Session, ToolCall, User, WorkspaceMembership

router = APIRouter(prefix="/api/projects/{project_id}/autonomy", tags=["projects"])
Database = Annotated[AsyncSession, Depends(get_db)]


async def owner(
    db: AsyncSession, request: Request, project_id: str, *, lock: bool = False
) -> Project:
    query = select(Project).where(Project.id == project_id)
    if lock:
        query = query.with_for_update()
    project = await db.scalar(query.execution_options(populate_existing=True))
    if not project:
        raise HTTPException(404, "Проект не найден")
    actor = request.state.actor_user_id
    if request.headers.get("x-agent-token"):
        raise HTTPException(403, "Настройки доступны владельцу в интерфейсе")
    if project.workspace_id:
        membership = await db.scalar(
            select(WorkspaceMembership)
            .join(User)
            .where(
                WorkspaceMembership.workspace_id == project.workspace_id,
                WorkspaceMembership.user_id == actor,
                WorkspaceMembership.revoked_at.is_(None),
                WorkspaceMembership.role == "owner",
                User.enabled.is_(True),
            )
        )
        if not membership:
            raise HTTPException(403, "Нужны права владельца пространства")
    elif actor:
        user = await db.get(User, actor)
        if not user or not user.is_operator or not user.enabled:
            raise HTTPException(403, "Нужны права оператора")
    return project


@router.get("")
async def read_rules(project_id: str, request: Request, db: Database) -> Rules:
    project = await owner(db, request, project_id)
    return Rules.model_validate(project.autonomy or {})


@router.put("")
async def change_rules(project_id: str, request: Request, db: Database, payload: Rules) -> Rules:
    project = await owner(db, request, project_id, lock=True)
    current = Rules.model_validate(project.autonomy or {})
    if current.revision != payload.revision:
        raise HTTPException(409, "Правила изменились. Обновите страницу")
    saved = payload.model_copy(update={"revision": uuid4().hex})
    project.autonomy = saved.model_dump()
    await db.commit()
    await emit_event(
        db,
        "project.autonomy",
        {
            "project_id": project.id,
            "enabled": saved.enabled,
            "revision": saved.revision,
            "actor": request.state.actor_user_id,
        },
    )
    return saved


@router.post("/stop")
async def stop_project(project_id: str, request: Request, db: Database) -> dict[str, int]:
    from agent.api import supervisor

    await owner(db, request, project_id)
    ids = list(
        await db.scalars(
            select(Session.id).where(
                Session.project_id == project_id,
                Session.status.in_(["running", "pending", "awaiting_confirmation"]),
            )
        )
    )
    await db.commit()
    for session_id in ids:
        await supervisor.stop(session_id)
    return {"requested": len(ids)}


@router.get("/history")
async def history(project_id: str, request: Request, db: Database) -> list[dict[str, str]]:
    await owner(db, request, project_id)
    calls = await db.scalars(
        select(ToolCall)
        .join(Session)
        .where(Session.project_id == project_id, ToolCall.policy_stamp.is_not(None))
        .order_by(ToolCall.created_at.desc())
        .limit(50)
    )
    return [
        {
            "tool": call.name,
            "decision": call.policy_stamp["decision"],
            "rule": call.policy_stamp["rule"],
            "status": call.status,
            "created_at": call.created_at.isoformat(),
        }
        for call in calls
        if call.policy_stamp
    ]
