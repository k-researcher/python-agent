from __future__ import annotations

import enum
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def new_id() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(UTC)


BOOTSTRAP_USER_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000002"


class SessionStatus(enum.StrEnum):
    pending = "pending"
    running = "running"
    awaiting_confirmation = "awaiting_confirmation"
    completed = "completed"
    stopped = "stopped"
    error = "error"
    interrupted = "interrupted"


class ToolCallStatus(enum.StrEnum):
    pending = "pending"
    awaiting_confirmation = "awaiting_confirmation"
    running = "running"
    completed = "completed"
    rejected = "rejected"
    cancelled = "cancelled"
    error = "error"


class ApprovalStatus(enum.StrEnum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"
    cancelled = "cancelled"


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    display_name: Mapped[str] = mapped_column(String(200))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    is_operator: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkspaceMembership(Base):
    __tablename__ = "workspace_memberships"
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "user_id", name="pk_workspace_memberships"),
        CheckConstraint(
            "role IN ('owner', 'admin', 'member', 'viewer')",
            name="ck_workspace_memberships_role",
        ),
        Index(
            "uq_workspace_memberships_active_owner",
            "workspace_id",
            unique=True,
            sqlite_where=text("role = 'owner' AND revoked_at IS NULL"),
            postgresql_where=text("role = 'owner' AND revoked_at IS NULL"),
        ),
    )

    workspace_id: Mapped[str] = mapped_column(
        ForeignKey(
            "workspaces.id", ondelete="CASCADE", name="fk_workspace_memberships_workspace_id"
        )
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE", name="fk_workspace_memberships_user_id")
    )
    role: Mapped[str] = mapped_column(String(20))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Project(Base):
    __tablename__ = "projects"

    autonomy: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    root_path: Mapped[str] = mapped_column(String(4096), unique=True)
    workspace_id: Mapped[str | None] = mapped_column(
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_projects_workspace_id"),
        nullable=True,
        index=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    sessions: Mapped[list[Session]] = relationship(back_populates="project")


class SharedSkillDefault(Base):
    """Whether a shared skill is on in projects that have no own choice for it."""

    __tablename__ = "shared_skill_defaults"

    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ProjectSkillSetting(Base):
    """The choice of one project to use a shared or a project skill."""

    __tablename__ = "project_skill_settings"
    __table_args__ = (
        PrimaryKeyConstraint("project_id", "scope", "name", name="pk_project_skill_settings"),
        CheckConstraint("scope IN ('shared', 'project')", name="ck_project_skill_settings_scope"),
    )

    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE", name="fk_project_skill_settings_project_id")
    )
    scope: Mapped[str] = mapped_column(String(10))
    name: Mapped[str] = mapped_column(String(64))
    enabled: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class McpServer(Base):
    """An MCP server that the owner added in the UI: a command over stdio or an address.

    It serves projects without a workspace. Secret environment values and secret header
    values are encrypted.
    """

    __tablename__ = "mcp_servers"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # Empty for a server over HTTP.
    command: Mapped[list[str]] = mapped_column(JSON)
    # Variable name -> encrypted value.
    env_secrets: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    # The MCP endpoint of a server over HTTP.
    url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    # Header name -> encrypted value, such as Authorization.
    header_secrets: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    # The protocol era over HTTP: "auto", "modern" or "legacy".
    http_protocol: Mapped[str] = mapped_column(String(10), default="auto")
    # How long one tool call may wait for the server, in seconds.
    call_timeout: Mapped[int] = mapped_column(Integer, default=120)
    # Empty: every project without a workspace.
    project_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    allowed_modes: Mapped[list[str]] = mapped_column(JSON, default=lambda: ["dev"])
    risk_level: Mapped[str] = mapped_column(String(30), default="network_access")
    allow_network: Mapped[bool] = mapped_column(Boolean, default=False)
    # Absolute directories that the sandbox opens for reading, such as /opt/homebrew.
    read_paths: Mapped[list[str]] = mapped_column(JSON, default=list)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # The result of the last check: {ok, checked_at, tools, error}.
    last_check: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Session(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        Index("ix_sessions_archived_updated_at", "archived", "updated_at"),
        CheckConstraint(
            "(llm_profile IS NOT NULL AND length(trim(llm_profile)) > 0 AND engine_profile IS NULL)"
            " OR (llm_profile IS NULL AND engine_profile IS NOT NULL"
            " AND length(trim(engine_profile)) > 0)",
            name="ck_sessions_backend",
        ),
        CheckConstraint("inbox_hop >= 0", name="ck_sessions_inbox_hop"),
        CheckConstraint(
            "notify_generation IS NULL OR (notify_generation > 0 AND parent_id IS NOT NULL)",
            name="ck_sessions_notify_generation",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="RESTRICT"))
    created_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT", name="fk_sessions_created_by_user_id"),
        nullable=True,
        index=True,
        default=None,
    )
    parent_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.id"), nullable=True, index=True
    )
    mode: Mapped[str] = mapped_column(String(50), default="dev")
    llm_profile: Mapped[str | None] = mapped_column(
        String(100).evaluates_none(), default="default", nullable=True, index=True
    )
    engine_profile: Mapped[str | None] = mapped_column(String(100), nullable=True)
    engine_state: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    title: Mapped[str] = mapped_column(String(300))
    status: Mapped[str] = mapped_column(String(50), default=SessionStatus.pending.value)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    run_generation: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    owner_epoch: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    owner_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    tool_progress: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    budget_state: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True, default=None)
    inbox_hop: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    notify_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    project: Mapped[Project] = relationship(back_populates="sessions")
    messages: Mapped[list[Message]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="Message.id"
    )
    tool_calls: Mapped[list[ToolCall]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


# A summary checkpoint is a user message with coverage data; other kinds have none.
SUMMARY_FIELDS_CHECK = (
    "(kind = 'summary' AND role = 'user' AND content IS NOT NULL AND content <> ''"
    " AND covers_until > 0 AND summary_version > 0 AND source_hash IS NOT NULL)"
    " OR (kind <> 'summary' AND covers_until IS NULL AND source_hash IS NULL"
    " AND summary_version IS NULL AND summary_model IS NULL)"
)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(SUMMARY_FIELDS_CHECK, name="ck_messages_summary_fields"),
        UniqueConstraint(
            "session_id",
            "covers_until",
            "source_hash",
            "summary_version",
            name="uq_messages_summary_checkpoint",
        ),
        Index("ix_messages_session_id_id", "session_id", "id"),
        Index("ix_messages_session_parent_id", "session_id", "parent_id"),
        Index("ix_messages_session_kind_coverage", "session_id", "kind", "covers_until", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(30))
    # Assigned when an assistant message is appended; old history is not inferred.
    run_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("messages.id", name="fk_messages_parent_id_messages", ondelete="SET NULL"),
        nullable=True,
    )
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    skipped: Mapped[bool] = mapped_column(Boolean, default=False)
    # "normal", later "summary" and "interrupted". Only "normal" and "summary" reach the model.
    kind: Mapped[str] = mapped_column(String(20), default="normal")
    reasoning_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    # User message: the requested level ("auto" or an effort). Assistant: the level sent.
    reasoning_effort: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # User message with files: the end of the typed text and the file names and sizes; the file
    # texts themselves are in the content (see agent.attachments).
    attachments: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Assistant message with reasoning: {"tokens", "exact", "seconds"} (see ReasoningStats).
    reasoning_stats: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Summary checkpoint only: the last covered source message ID (inclusive), the hash of
    # the covered source, the checkpoint format version and the model profile (None: local).
    covers_until: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    summary_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    session: Mapped[Session] = relationship(back_populates="messages")


class ToolCall(Base):
    __tablename__ = "tool_calls"

    policy_stamp: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    __table_args__ = (Index("ix_tool_calls_session_status", "session_id", "status"),)

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(100))
    arguments: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    risk_level: Mapped[str] = mapped_column(String(50))
    executor: Mapped[str] = mapped_column(String(20), default="python", server_default="python")
    native_item_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    native_request_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    source_revision: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default=ToolCallStatus.pending.value)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    session: Mapped[Session] = relationship(back_populates="tool_calls")
    approval: Mapped[Approval | None] = relationship(
        back_populates="tool_call", cascade="all, delete-orphan", uselist=False
    )


class EngineTurn(Base):
    __tablename__ = "engine_turns"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "generation", "input_message_id", name="uq_engine_turns_input"
        ),
        CheckConstraint(
            "state IN ('prepared', 'dispatched', 'done')", name="ck_engine_turns_state"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    generation: Mapped[int] = mapped_column(Integer)
    input_message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"))
    submission_id: Mapped[str] = mapped_column(String(36), unique=True, default=new_id)
    native_turn_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    state: Mapped[str] = mapped_column(String(20), default="prepared")
    last_item_ids: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    outcome: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    tool_call_id: Mapped[str] = mapped_column(
        ForeignKey("tool_calls.id", ondelete="CASCADE"), unique=True
    )
    status: Mapped[str] = mapped_column(
        String(30), default=ApprovalStatus.pending.value, index=True
    )
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    executor: Mapped[str] = mapped_column(String(20), default="python", server_default="python")
    scope: Mapped[str] = mapped_column(String(20), default="request", server_default="request")
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    tool_call: Mapped[ToolCall] = relationship(back_populates="approval")


class SessionRunOutcome(Base):
    __tablename__ = "session_run_outcomes"
    __table_args__ = (
        CheckConstraint(
            "status IN ('completed', 'stopped', 'error', 'interrupted')",
            name="ck_session_run_outcomes_status",
        ),
        CheckConstraint(
            "(notice_target_id IS NULL AND notice_hop IS NULL AND notice_content IS NULL "
            "AND notice_message_id IS NULL AND notice_skipped_at IS NULL) OR "
            "(notice_target_id IS NOT NULL AND notice_hop IS NOT NULL "
            "AND notice_content IS NOT NULL AND notice_hop >= 0 "
            "AND length(notice_content) BETWEEN 1 AND 8000)",
            name="ck_session_run_outcomes_notice",
        ),
        Index(
            "ix_session_run_outcomes_notice",
            "notice_skipped_at",
            "notice_target_id",
            "created_at",
            "session_id",
            "generation",
        ),
    )

    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), primary_key=True
    )
    generation: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(50))
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    notice_target_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    notice_hop: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notice_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    notice_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Mutable dispatch state only; the notice snapshot above remains immutable.
    notice_skipped_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SessionInbox(Base):
    __tablename__ = "session_inbox"
    __table_args__ = (
        CheckConstraint("kind IN ('message', 'child_finished')", name="ck_session_inbox_kind"),
        CheckConstraint("length(content) BETWEEN 1 AND 8000", name="ck_session_inbox_content"),
        CheckConstraint("hop >= 0", name="ck_session_inbox_hop"),
        CheckConstraint(
            "NOT (delivered_at IS NOT NULL AND rejected_at IS NOT NULL)",
            name="ck_session_inbox_closed",
        ),
        UniqueConstraint("dedupe_key", name="uq_session_inbox_dedupe_key"),
        Index(
            "ix_session_inbox_pending",
            "target_session_id",
            "delivered_at",
            "rejected_at",
            "created_at",
            "id",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    target_session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    sender_session_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    kind: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    hop: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    dedupe_key: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rejected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=True, index=True
    )
    type: Mapped[str] = mapped_column(String(100))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class OutboundAudit(Base):
    __tablename__ = "outbound_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    category: Mapped[str] = mapped_column(String(50))
    destination: Mapped[str] = mapped_column(String(2048))
    operation: Mapped[str] = mapped_column(String(100))
    payload_bytes: Mapped[int] = mapped_column(Integer, default=0)
    payload_sha256: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(30), default="started")
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    # LLM attempt fields. One row covers one HTTP attempt: "started", then a terminal status.
    inference_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    purpose: Mapped[str | None] = mapped_column(String(20), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    wire_version: Mapped[str | None] = mapped_column(String(96), nullable=True)
    raw_estimate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    factor: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pricing_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    cost_amount: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_kind: Mapped[str | None] = mapped_column(String(30), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TokenCalibration(Base):
    """Correction factor of the token estimate for one provider, model and wire version."""

    __tablename__ = "token_calibrations"
    __table_args__ = (
        PrimaryKeyConstraint("provider", "model", "wire_version", name="pk_token_calibrations"),
        CheckConstraint("factor BETWEEN 0.5 AND 4.0", name="ck_token_calibrations_factor"),
        CheckConstraint("samples >= 0", name="ck_token_calibrations_samples"),
    )

    provider: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    wire_version: Mapped[str] = mapped_column(String(96))
    factor: Mapped[float] = mapped_column(Float(precision=53), default=1.0, server_default="1.0")
    samples: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    content: Mapped[str] = mapped_column(Text)
    content_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    keywords: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    document_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    source_session_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class AuthSession(Base):
    """Browser login. Only the SHA-256 of the cookie value is stored."""

    __tablename__ = "auth_sessions"

    id_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT", name="fk_auth_sessions_user_id"),
        nullable=True,
        index=True,
        default=None,
    )
    csrf_token: Mapped[str] = mapped_column(String(64))
    user_agent: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuthBootstrapCode(Base):
    """One-time login link code. Only the SHA-256 of the code is stored."""

    __tablename__ = "auth_bootstrap_codes"

    code_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT", name="fk_auth_bootstrap_codes_user_id"),
        nullable=True,
        index=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class TeamRole(Base):
    """Роль из библиотеки личного проекта. Начатые раунды имеют свою копию."""

    __tablename__ = "team_roles"
    __table_args__ = (UniqueConstraint("project_id", "name_key", name="uq_team_role_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(60))
    name_key: Mapped[str] = mapped_column(String(180))
    instruction: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)


class TeamRoom(Base):
    """Личное обсуждение с ограничением числа ходов и уточнений пользователя."""

    __tablename__ = "team_rooms"
    __table_args__ = (
        UniqueConstraint("owner", "request_id", name="uq_team_request"),
        UniqueConstraint("slot", name="uq_team_slot"),
        Index("ix_team_history", "owner", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    owner: Mapped[str] = mapped_column(ForeignKey("auth_sessions.id_hash", ondelete="CASCADE"))
    request_id: Mapped[str] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    goal: Mapped[str] = mapped_column(Text)
    profiles: Mapped[dict[str, str]] = mapped_column(JSON)
    revision: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(20), default="parallel")
    # Только одна активная команда на встроенный сервер. Завершённые освобождают место.
    slot: Mapped[int | None] = mapped_column(Integer, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    events: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
