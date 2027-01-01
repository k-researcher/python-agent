from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.modes import SessionMode


def _assume_utc(value: datetime) -> datetime:
    """SQLite drops the time zone: a stored value without one is UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


# Response time stamps always carry the time zone, so a browser does not read them as local time.
UtcDatetime = Annotated[datetime, AfterValidator(_assume_utc)]


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    root_path: str = Field(min_length=1, max_length=4096)


class ProjectRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    root_path: str
    created_at: UtcDatetime


class SessionBudgetRequest(BaseModel):
    """Optional per-session limits; each value must be positive and finite."""

    max_steps: int | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_cost: str | None = None
    deadline_seconds: float | None = Field(default=None, gt=0)

    @field_validator("max_cost")
    @classmethod
    def _validate_max_cost(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("max_cost must be a decimal string") from exc
        if not parsed.is_finite() or parsed <= 0:
            raise ValueError("max_cost must be a positive finite decimal")
        return value


class SessionBudgetRead(BaseModel):
    """Durable limits and consumed usage of a session budget."""

    max_steps: int
    max_tokens: int | None
    max_cost: str | None
    deadline_seconds: float | None
    steps: int
    known_tokens: int
    known_cost: str
    has_unknown_tokens: bool
    has_unknown_cost: bool
    started_at: UtcDatetime | None
    stop_reason: str | None


class AttachmentIn(BaseModel):
    """A text file attached to a user message."""

    name: str = Field(min_length=1, max_length=255)
    text: str = Field(max_length=1024 * 1024)


class AttachmentFile(BaseModel):
    name: str
    size: int
    chars: int


class MessageAttachments(BaseModel):
    # Number of characters of typed text at the start of the content; the files follow it.
    text_end: int
    files: list[AttachmentFile]


class ReasoningStats(BaseModel):
    # Reasoning tokens: the provider count when "exact", else the number of stream fragments.
    tokens: int | None
    exact: bool
    # Time from the first to the last reasoning fragment; None without a stream.
    seconds: float | None


class SessionCreate(BaseModel):
    project_id: str
    prompt: str = Field(max_length=2_000_000)
    attachments: list[AttachmentIn] = Field(default_factory=list)
    mode: SessionMode = "dev"
    llm_profile: str | None = Field(default=None, min_length=1, max_length=100)
    engine_profile: str | None = Field(default=None, min_length=1, max_length=100)
    reasoning_effort: str | None = Field(default=None, max_length=20)
    title: str | None = Field(default=None, max_length=300)
    auto_start: bool = True
    budget: SessionBudgetRequest | None = None

    @model_validator(mode="after")
    def one_backend(self) -> Self:
        if self.engine_profile is not None and self.llm_profile is not None:
            raise ValueError("llm_profile and engine_profile are mutually exclusive")
        if not self.prompt.strip() and not self.attachments:
            raise ValueError("prompt must contain text or attachments")
        return self


class MonitorProgressRead(BaseModel):
    """Only public counters and fixed codes, never tool inputs, outputs or fingerprints."""

    actions: int
    repeats: int
    errors: int
    stagnant_actions: int
    stagnant_seconds: int
    last_progress_at: UtcDatetime | None
    evidence: Literal["read", "mutation", "check_passed", "check_failed", "result"] | None
    state: Literal["normal", "warning", "blocked"]
    reason: Literal[
        "repeated_error", "repeated_result", "no_progress", "invalid_tool_call", "failed_check"
    ] | None


class MonitorRowRead(BaseModel):
    """One agent in the "now working" list: active and recently finished sessions."""

    session_id: str
    parent_id: str | None
    project_id: str
    project: str
    title: str
    status: str
    model: str
    mode: str
    action_kind: str
    action_text: str
    duration_seconds: int
    idle_seconds: int
    cost: str
    has_unknown_cost: bool
    progress: MonitorProgressRead | None = None


class SessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    parent_id: str | None
    mode: str
    llm_profile: str | None
    engine_profile: str | None = None
    engine_state: dict[str, Any] | None = None
    configuration: dict[str, Any]
    title: str
    status: str
    error: str | None
    archived: bool
    run_generation: int = 0
    revision: int = 0
    error_code: str | None = None
    # Populated by agent.api; the message-tree fork route returns it as None.
    budget: SessionBudgetRead | None = None
    created_at: UtcDatetime
    updated_at: UtcDatetime


class SessionModelChange(BaseModel):
    llm_profile: str = Field(min_length=1, max_length=100)


class ChatPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: SessionMode | None = None
    reasoning_effort: str | None = Field(default=None, min_length=1, max_length=20)


class MessageCreate(BaseModel):
    content: str = Field(max_length=2_000_000)
    # Level for this message and the tool loop that follows it: "auto" or a model level.
    reasoning_effort: str | None = Field(default=None, max_length=20)
    attachments: list[AttachmentIn] = Field(default_factory=list)

    @field_validator("content")
    @classmethod
    def reject_nul(cls, content: str) -> str:
        if "\x00" in content:
            raise ValueError("NUL is not allowed in messages")
        return content

    @model_validator(mode="after")
    def text_or_files(self) -> Self:
        if not self.content.strip() and not self.attachments:
            raise ValueError("content must contain text or attachments")
        return self


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    role: str
    content: str | None
    tool_call_id: str | None
    tool_calls: list[dict[str, Any]] | None
    token_count: int | None
    skipped: bool
    kind: str
    reasoning_content: str | None
    reasoning_effort: str | None
    covers_until: int | None
    source_hash: str | None
    summary_version: int | None
    summary_model: str | None
    attachments: MessageAttachments | None = None
    reasoning_stats: ReasoningStats | None = None
    created_at: UtcDatetime


class ApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]
    comment: str | None = Field(default=None, max_length=10_000)
    generation: int | None = Field(default=None, ge=0)
    executor: Literal["python", "engine"] | None = None


class ApprovalRead(BaseModel):
    id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    risk_level: str
    status: str
    comment: str | None
    created_at: UtcDatetime
    generation: int | None = None
    executor: str = "python"
    scope: Literal["request", "turn"] = "request"
    request_id: str | None = None
    expires_at: UtcDatetime | None = None


class EventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str | None
    type: str
    payload: dict[str, Any]
    created_at: UtcDatetime


class OutboundAuditRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str | None
    category: str
    destination: str
    operation: str
    payload_bytes: int
    payload_sha256: str
    status: str
    detail: str | None
    created_at: UtcDatetime


class KnowledgeDocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    content: str
    content_sha256: str
    keywords: str
    document_metadata: dict[str, Any]
    source_session_id: str | None
    created_at: UtcDatetime
    updated_at: UtcDatetime
