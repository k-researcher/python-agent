import type {
  Approval,
  AttachmentInput,
  ChatPreferences,
  ContextStats,
  Message,
  MonitorAdmission,
  MonitorRow,
  OutboundAudit,
  Project,
  PublicConfig,
  Session,
  SnapshotStamp,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// The CSRF token lives only in memory; the session itself is an HttpOnly cookie.
let csrfToken = "";

export function setCsrfToken(value: string): void {
  csrfToken = value;
}

const MUTATING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

/** A validation error comes as a list of {loc, msg}; join it into one readable line. */
function validationText(detail: unknown): string | null {
  if (!Array.isArray(detail)) return null;
  const parts = detail
    .filter((item): item is { loc?: unknown; msg: string } => typeof item?.msg === "string")
    .map((item) => (Array.isArray(item.loc) && item.loc.length ? `${item.loc.join(".")}: ${item.msg}` : item.msg));
  return parts.length ? parts.join("; ") : null;
}

export async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const method = (options?.method ?? "GET").toUpperCase();
  const response = await fetch(url, {
    ...options,
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      ...(MUTATING.has(method) && csrfToken ? { "X-Agent-CSRF": csrfToken } : {}),
      ...(options?.headers ?? {}),
    },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    const detail = typeof body.detail === "string" ? body.detail : validationText(body.detail);
    throw new ApiError(detail ?? `HTTP ${response.status}`, response.status);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export interface CreateSessionInput {
  project_id: string;
  prompt: string;
  mode?: string;
  llm_profile?: string;
  engine_profile?: string;
  reasoning_effort?: string;
  title?: string;
  auto_start?: boolean;
  attachments?: AttachmentInput[];
}

// Object form (session store — forwards optional NewSession fields) and legacy
// positional form used by App.vue are both supported.
function createSessionRequest(projectId: string, prompt: string, mode: string, llmProfile: string): Promise<Session>;
function createSessionRequest(input: CreateSessionInput): Promise<Session>;
function createSessionRequest(
  a: CreateSessionInput | string,
  b?: string,
  c?: string,
  d?: string,
): Promise<Session> {
  const input = typeof a === "object" && a !== null
    ? a
    : {
        project_id: String(a),
        prompt: String(b ?? ""),
        mode: c,
        llm_profile: d,
        reasoning_effort: undefined as string | undefined,
        title: undefined as string | undefined,
        auto_start: true,
      };
  return request<Session>("/api/sessions", {
    method: "POST",
    body: JSON.stringify({
      project_id: input.project_id,
      prompt: input.prompt,
      mode: input.mode,
      llm_profile: input.llm_profile,
      reasoning_effort: input.reasoning_effort ?? null,
      title: input.title,
      auto_start: input.auto_start ?? true,
      attachments: input.attachments ?? [],
    }),
  });
}

async function snapshot<T extends object>(sessionId: string, resource: string): Promise<T & SnapshotStamp> {
  const envelope = await request<{ data: T; run_generation: number; revision: number; consistent: boolean; completed_streams?: SnapshotStamp["completed_streams"] }>(
    `/api/sessions/${sessionId}/snapshot/${resource}`,
  );
  return Object.assign(Array.isArray(envelope.data) ? [...envelope.data] : { ...envelope.data }, { run_generation: envelope.run_generation,
    revision: envelope.revision, consistent: envelope.consistent,
    ...(envelope.completed_streams ? { completed_streams: envelope.completed_streams } : {}) }) as T & SnapshotStamp;
}

export const api = {
  monitor: (signal?: AbortSignal): Promise<MonitorRow[]> => request("/api/monitor", { signal }),
  monitorAdmission: (signal?: AbortSignal): Promise<MonitorAdmission | null> =>
    request("/api/monitor/admission", { signal, cache: "no-store" }),
  config: (): Promise<PublicConfig> => request<PublicConfig>("/api/config/public"),
  projects: (): Promise<Project[]> => request<Project[]>("/api/projects"),
  createProject: (name: string, rootPath: string): Promise<Project> =>
    request<Project>("/api/projects", {
      method: "POST",
      body: JSON.stringify({ name, root_path: rootPath }),
    }),
  sessions: (): Promise<Session[]> => request<Session[]>("/api/sessions"),
  archivedSessions: (): Promise<Session[]> => request<Session[]>("/api/sessions?archived=true"),
  createSession: createSessionRequest,
  session: (sessionId: string): Promise<Session> =>
    snapshot<Session>(sessionId, "session"),
  messages: (sessionId: string): Promise<Message[]> =>
    snapshot<Message[]>(sessionId, "messages"),
  children: (sessionId: string): Promise<Session[]> =>
    snapshot<Session[]>(sessionId, "children"),
  audit: (sessionId: string): Promise<OutboundAudit[]> =>
    snapshot<OutboundAudit[]>(sessionId, "audit"),
  context: (sessionId: string): Promise<ContextStats> =>
    snapshot<ContextStats>(sessionId, "context"),
  sendMessage: (
    sessionId: string,
    content: string,
    reasoningEffort?: string,
    attachments: AttachmentInput[] = [],
  ): Promise<Message> =>
    request<Message>(`/api/sessions/${sessionId}/messages`, {
      method: "POST",
      body: JSON.stringify({
        content,
        reasoning_effort: reasoningEffort && reasoningEffort.trim() !== "" ? reasoningEffort : null,
        attachments,
      }),
    }),
  approvals: (sessionId: string): Promise<Approval[]> =>
    snapshot<Approval[]>(sessionId, "approvals"),
  resolveApproval: (
    approvalId: string,
    decision: "approve" | "reject",
    comment?: string,
    identity?: { generation: number | null; executor: "engine" },
  ): Promise<{ session_id: string; decision: string }> =>
    request(`/api/approvals/${approvalId}`, {
      method: "POST",
      body: JSON.stringify({ decision, comment: comment || null, ...identity }),
    }),
  stop: (sessionId: string): Promise<{ stopped: boolean }> =>
    request(`/api/sessions/${sessionId}/stop`, { method: "POST" }),
  archive: (sessionId: string): Promise<{ archived: boolean }> =>
    request(`/api/sessions/${sessionId}/archive`, { method: "POST" }),
  unarchive: (sessionId: string): Promise<{ archived: boolean }> =>
    request(`/api/sessions/${sessionId}/unarchive`, { method: "POST" }),
  setChatPreferences: (id: string, patch: ChatPreferences): Promise<Session> =>
    request<Session>(`/api/sessions/${id}/preferences`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  setSessionModel: (sessionId: string, llmProfile: string): Promise<Session> =>
    request<Session>(`/api/sessions/${sessionId}/model`, {
      method: "POST",
      body: JSON.stringify({ llm_profile: llmProfile }),
    }),
  /** Deletes the session with its history; children only when asked explicitly. */
  deleteSession: (sessionId: string, withChildren: boolean): Promise<void> =>
    request(`/api/sessions/${sessionId}${withChildren ? "?with_children=true" : ""}`, { method: "DELETE" }),
  /** Deletes the project records; the server checks the typed name. Files stay on disk. */
  deleteProject: (projectId: string, name: string): Promise<void> =>
    request(`/api/projects/${projectId}?name=${encodeURIComponent(name)}`, { method: "DELETE" }),
};
