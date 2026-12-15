"""Workspace membership and role checks using a disposable SQLite database."""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from agent.models import Base, Project, Session, User, Workspace, WorkspaceMembership, utcnow
from agent.workspace_policy import WorkspaceRole
from agent.workspace_service import (
    WorkspaceAccessDenied,
    accessible_projects_statement,
    require_project_access,
    require_session_access,
)


@pytest.fixture
async def workspace_db() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            db.add_all([Workspace(id=key, name=key) for key in ("a", "b")])
            db.add_all(
                [
                    User(
                        id=key,
                        display_name=key,
                        enabled=key != "disabled",
                        is_operator=key == "operator",
                    )
                    for key in (
                        "owner",
                        "admin",
                        "member",
                        "viewer",
                        "disabled",
                        "revoked",
                        "outsider",
                        "operator",
                    )
                ]
            )
            await db.flush()
            for key in ("owner", "admin", "member", "viewer", "disabled", "revoked"):
                db.add(
                    WorkspaceMembership(
                        workspace_id="a",
                        user_id=key,
                        role="member" if key in {"disabled", "revoked"} else key,
                        revoked_at=utcnow() if key == "revoked" else None,
                    )
                )
            db.add_all(
                [
                    Project(id=key, name=key, root_path=f"/{key}", workspace_id=ws)
                    for key, ws in (("proj-a", "a"), ("proj-b", "b"), ("personal", None))
                ]
            )
            await db.flush()
            db.add_all(
                [
                    Session(id=key, project_id=project, title=key, created_by_user_id=creator)
                    for key, project, creator in (
                        ("owned", "proj-a", "member"),
                        ("other", "proj-a", "owner"),
                        ("unowned", "proj-a", None),
                        ("foreign", "proj-b", None),
                        ("personal-session", "personal", None),
                    )
                ]
            )
            await db.commit()
            yield db
    finally:
        await engine.dispose()


@pytest.mark.parametrize("actor", [None, "", "outsider", "operator", "revoked", "disabled"])
async def test_ineligible_actor_has_no_workspace_access(
    workspace_db: AsyncSession, actor: str | None
) -> None:
    assert (await workspace_db.scalars(accessible_projects_statement(actor))).all() == []
    with pytest.raises(WorkspaceAccessDenied):
        await require_project_access(workspace_db, actor, "proj-a")
    with pytest.raises(WorkspaceAccessDenied):
        await require_session_access(workspace_db, actor, "owned")


async def test_project_scope_and_viewer_cannot_run(workspace_db: AsyncSession) -> None:
    projects = await workspace_db.scalars(accessible_projects_statement("viewer"))
    assert [project.id for project in projects] == ["proj-a"]
    _, access = await require_project_access(workspace_db, "viewer", "proj-a")
    assert access.role is WorkspaceRole.VIEWER
    assert access.capabilities.view_project
    with pytest.raises(WorkspaceAccessDenied):
        await require_project_access(workspace_db, "viewer", "proj-a", run=True)
    _, access = await require_project_access(workspace_db, "member", "proj-a", run=True)
    assert access.capabilities.run_agent
    for project_id in ("proj-b", "personal", "missing"):
        with pytest.raises(WorkspaceAccessDenied):
            await require_project_access(workspace_db, "member", project_id)


@pytest.mark.parametrize(
    ("actor", "session", "allowed"),
    [
        ("owner", "unowned", True),
        ("admin", "other", True),
        ("member", "owned", True),
        ("member", "other", False),
        ("member", "unowned", False),
        ("viewer", "owned", False),
        ("owner", "foreign", False),
        ("owner", "personal-session", False),
        ("owner", "missing", False),
    ],
)
async def test_session_control_is_role_and_creator_scoped(
    workspace_db: AsyncSession, actor: str, session: str, allowed: bool
) -> None:
    if allowed:
        row, _ = await require_session_access(workspace_db, actor, session, control=True)
        assert row.id == session
    else:
        with pytest.raises(WorkspaceAccessDenied):
            await require_session_access(workspace_db, actor, session, control=True)


async def test_viewer_can_read_a_workspace_session(workspace_db: AsyncSession) -> None:
    row, access = await require_session_access(workspace_db, "viewer", "owned")
    assert row.id == "owned"
    assert access.role is WorkspaceRole.VIEWER
