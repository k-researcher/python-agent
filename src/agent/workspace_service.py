"""Database-backed authorization for workspace-scoped resources.

This service is deliberately separate from the legacy personal-project API.
A missing identity, membership or resource never grants workspace access.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Select, false, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from agent.models import Project, Session, User, WorkspaceMembership
from agent.workspace_policy import (
    WorkspaceCapabilities,
    WorkspaceRole,
    can_control_session,
    workspace_capabilities,
)

_ROLES = tuple(role.value for role in WorkspaceRole)


class WorkspaceAccessDenied(LookupError):
    """Use the same result for a missing resource and an inaccessible one."""


@dataclass(frozen=True, slots=True)
class WorkspaceAccess:
    role: WorkspaceRole
    capabilities: WorkspaceCapabilities


def _active_membership(user_id: str | None) -> Sequence[ColumnElement[bool]]:
    if not user_id:
        return (false(),)
    return (
        User.id == user_id,
        User.enabled.is_(True),
        WorkspaceMembership.revoked_at.is_(None),
        WorkspaceMembership.role.in_(_ROLES),
    )


def accessible_projects_statement(user_id: str | None) -> Select[tuple[Project]]:
    """List workspace projects only, not legacy projects without a workspace."""
    return (
        select(Project)
        .join(WorkspaceMembership, WorkspaceMembership.workspace_id == Project.workspace_id)
        .join(User, User.id == WorkspaceMembership.user_id)
        .where(*_active_membership(user_id))
    )


async def require_project_access(
    db: AsyncSession, user_id: str | None, project_id: str, *, run: bool = False
) -> tuple[Project, WorkspaceAccess]:
    statement = (
        accessible_projects_statement(user_id)
        .add_columns(WorkspaceMembership.role)
        .where(Project.id == project_id)
    )
    row = (await db.execute(statement)).one_or_none()
    if row is None:
        raise WorkspaceAccessDenied("workspace access denied")
    project, role = row
    access = WorkspaceAccess(WorkspaceRole(role), workspace_capabilities(role))
    if run and not access.capabilities.run_agent:
        raise WorkspaceAccessDenied("workspace access denied")
    return project, access


async def require_session_access(
    db: AsyncSession, user_id: str | None, session_id: str, *, control: bool = False
) -> tuple[Session, WorkspaceAccess]:
    statement = (
        select(Session, WorkspaceMembership.role)
        .join(Project, Project.id == Session.project_id)
        .join(WorkspaceMembership, WorkspaceMembership.workspace_id == Project.workspace_id)
        .join(User, User.id == WorkspaceMembership.user_id)
        .where(Session.id == session_id, *_active_membership(user_id))
    )
    row = (await db.execute(statement)).one_or_none()
    if row is None:
        raise WorkspaceAccessDenied("workspace access denied")
    session, role = row
    if control and not can_control_session(role, user_id or "", session.created_by_user_id):
        raise WorkspaceAccessDenied("workspace access denied")
    return session, WorkspaceAccess(WorkspaceRole(role), workspace_capabilities(role))
