import { computed, onBeforeUnmount, ref, watch } from "vue";
import { ApiError, request } from "../api/client";

export type Role = string;
export type Profiles = Record<Role, string>;
export interface Member { id: string; role: string; version: number; profile: string }
export interface Lineup { members: Member[]; writer: string | null; reviewer: string | null }
export interface ProjectRole { id: string; name: string; instruction: string; version: number; builtin?: boolean }
export function classic(profiles: Profiles): Lineup {
  return {
    members: ["analyst", "critic", "lead"].map((role, i) => ({
      id: "m" + (i + 1), role, version: 1, profile: profiles[role] ?? "",
    })),
    writer: "m3", reviewer: profiles.critic && profiles.critic !== profiles.lead ? "m2" : null,
  };
}
export function reserved(lineup: Lineup) {
  return lineup.reviewer ? 4 : lineup.writer ? 1 : 0;
}

export const stages = {
  discussed: "Обсуждение завершено", unverified: "Итог без проверки",
  dialogue: "Свободный диалог", parallel: "Независимый разбор", draft: "Подготовка ответа", review: "Проверка ответа",
  revision: "Исправление", recheck: "Повторная проверка", question: "Вопрос участнику",
  completed: "Готово", blocked: "Нужно решение", stopped: "Остановлено", interrupted: "Прервано", error: "Ошибка",
};

export interface Source {
  link?: boolean; path?: string; name: string; text: string; kind: string; access: "read"|"review"|"auto";
}
export interface TeamMember { profile: string; title: string; id: string; model: string }
export interface Entry {
  recovery?: {fallback: Record<string,string>};
  previous_profiles?: Profiles;
  sources?: string[];
  retrying?: boolean;
  patches?: {path:string; diff:string; error?:string; access:string}[];
  applied?: {draft:number;index:number;copy?:string;error?:string}[];
  seq: number;
  at: string;
  kind: string;
  role: Role | "user" | "system";
  profile?: string;
  title?: string;
  recipient?: string;
  text: string;
  round?: number;
  to?: Role | "all";
  reply_to?: number;
  verdict?: "accept" | "revise" | "blocked";
  responds_to?: number[];
  elapsed_ms?: number;
  cost_usd?: string | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
}

interface Summary {
  id: string;
  status: keyof typeof stages;
  goal: string;
}

export interface Room extends Summary {
  lineup?: Lineup | null;
  titles?: Record<string, string>;
  steps?: number | null;
  unlimited?: boolean;
  sources?: string[];
  directories?: string[];
  project_context?: boolean;
  access?: string[];
  copy_access?: string[];
  can_retry?: boolean;
  mode?: "structured" | "dialogue";
  profiles: Profiles;
  active: boolean;
  version: number;
  events: Entry[];
  /** One until the discussion is continued in the same room. */
  round?: number;
  rounds_left?: number;
  questions_left?: number;
  /** Fingerprint of the destinations the page shows; every new run sends one back. */
  consent?: Record<string, string | null>;
  /** Why a continuation or a question is closed, by role and for the whole team. */
  issues?: Record<string, string>;
}

const CHECKS = ["review", "recheck"];
const to: Record<string, string> = { all: "всем", analyst: "аналитику", critic: "критику", lead: "ведущему" };
const of: Record<string, string> = { analyst: "аналитика", critic: "критика", lead: "ведущего" };

function isRole(value: Entry["role"]): value is Role {
  return value in of;
}

export const roundOf = (entry: Entry): number => entry.round ?? 1;

/** The answer that the last acceptance belongs to. An old approval never covers a new answer. */
export function finalAnswerOf(room: Room): Entry | undefined {
  const writer = room.lineup ? room.lineup.writer : "lead";
  if (room.status === "unverified" && writer && !room.lineup?.reviewer) {
    return room.events.find(e => e.kind === "draft" && e.role === writer && roundOf(e) === room.round);
  }
  if (room.status !== "completed") return;
  const check = [...room.events].reverse().find(
    (e) => e.verdict === "accept" && CHECKS.includes(e.kind));
  if (!check || check.role !== (room.lineup ? room.lineup.reviewer : "critic")
    || (room.round !== undefined && roundOf(check) !== room.round)) return;
  return room.events.find((e) =>
    check.responds_to?.includes(e.seq) && e.role === writer && roundOf(e) === roundOf(check)
    && e.kind === (check.kind === "review" ? "draft" : "revision"));
}

/** The history without the service handoff and the answer that is shown above it. */
export function timelineOf(room: Room): Entry[] {
  const shown = finalAnswerOf(room)?.seq;
  return room.events.filter((e) => !["handoff", "dialogue","materials"].includes(e.kind) && (e.kind !== "attempt" || e.retrying) && e.seq !== shown);
}

export function entryLabel(entry: Entry, labels: Record<string, string>): string {
  if (entry.recipient) {
    const kind = entry.kind === "share" ? "Сообщение" : entry.kind === "note" ? "Уточнение" : "Вопрос";
    if (entry.kind !== "peer_answer") return kind + " → " + entry.recipient + " · " + entry.to
      + (entry.kind === "ask" ? " · №" + entry.seq : "");
  }
  if (entry.title && entry.kind === "answer") return "Личный ответ";
  if (entry.kind === "ask" && entry.to) return `Вопрос ${to[entry.to]} · №${entry.seq}`;
  if (entry.kind === "peer_answer") return `Ответ на вопрос №${entry.reply_to}`;
  if (entry.kind === "share" && entry.to) return `Сообщение ${to[entry.to]}`;
  if (entry.kind === "note" && entry.to) return `Уточнение ${to[entry.to]}`;
  if (entry.kind === "question" && entry.to) return `Вопрос ${to[entry.to]}`;
  if (entry.kind === "answer" && isRole(entry.role)) return `Ответ ${of[entry.role]}`;
  return labels[entry.kind] ?? entry.kind;
}

export function useTeam(project: () => string | null) {
  const history = ref<Summary[]>([]);
  const room = ref<Room | null>(null);
  const loading = ref(false);
  const error = ref("");
  const disconnected = ref(false);
  const url = computed(() => "/api/projects/" + encodeURIComponent(project() ?? "") + "/team");
  let epoch = 0;
  let controller = new AbortController();
  let following = -1;
  let pending: { body: string; key: string } | null = null;

  function reset() {
    epoch++;
    controller.abort();
    controller = new AbortController();
    following = -1;
    disconnected.value = loading.value = false;
    room.value = null;
    error.value = "";
    pending = null;
  }

  function apply(next: Room) {
    if (room.value?.id === next.id && room.value.version >= next.version) return;
    room.value = next;
    const entry = { id: next.id, goal: next.goal.slice(0, 100), status: next.status };
    const index = history.value.findIndex((item) => item.id === next.id);
    if (index >= 0) history.value[index] = entry;
    else history.value.unshift(entry);
  }

  function report(cause: unknown) {
    if (cause instanceof ApiError && [401, 403, 404].includes(cause.status)) {
      reset();
      history.value = [];
    }
    error.value = cause instanceof ApiError ? cause.message : "Нет связи с сервером. Обновите обсуждение.";
  }

  async function follow(id: string, current: number) {
    following = current;
    let delay = 500;
    try {
      while (epoch === current && room.value?.active) {
        try {
          const data = await request<Room>(url.value + "/" + id + "?after=" + room.value.version,
            { signal: controller.signal });
          if (epoch !== current) return;
          disconnected.value = false;
          delay = 500;
          apply(data);
        } catch (cause) {
          if (epoch !== current) return;
          if (cause instanceof ApiError && cause.status < 500) {
            report(cause);
            return;
          }
          disconnected.value = true;
          await new Promise((done) => setTimeout(done, delay));
          delay = Math.min(8000, delay * 2);
        }
      }
    } finally {
      if (following === current) following = -1;
    }
  }

  async function open(id?: string) {
    reset();
    const current = epoch;
    if (!project() || id === "") return;
    loading.value = true;
    try {
      const signal = controller.signal;
      if (!id) {
        const entries = await request<Summary[]>(url.value, { signal });
        if (current !== epoch) return;
        history.value = entries;
        id = entries[0]?.id;
      }
      if (id) {
        const data = await request<Room>(url.value + "/" + id, { signal });
        if (current !== epoch) return;
        apply(data);
        void follow(id, current);
      }
    } catch (cause) {
      if (current === epoch) report(cause);
    } finally {
      if (current === epoch) loading.value = false;
    }
  }

  async function send(
    action: "start" | "notes" | "stop" | "continue" | "ask" | "retry" | "apply", payload?: object) {
    if (loading.value || !project()) return false;
    const current = epoch;
    error.value = "";
    loading.value = true;
    try {
      const suffix = action === "start" ? "" : "/" + room.value!.id + "/" + action;
      // Повтор после потери ответа сервера должен вернуть то же обсуждение.
      const body = JSON.stringify(payload ?? {});
      if (payload && pending?.body !== body) pending = { body, key: crypto.randomUUID() };
      const data = await request<Room>(url.value + suffix, {
        method: "POST", signal: controller.signal,
        body: payload ? JSON.stringify({ ...payload, request_id: pending?.key }) : undefined,
      });
      if (current !== epoch) return false;
      pending = null;
      apply(data);
      // A started, continued or asked room changes on the server: wait for its events.
      if (data.active && following !== current) void follow(data.id, current);
      return true;
    } catch (cause) {
      if (current === epoch) report(cause);
      return false;
    } finally {
      if (current === epoch) loading.value = false;
    }
  }

  async function preview(profiles: Profiles | Lineup, signal: AbortSignal) {
    return request<Pick<Room, "steps" | "unlimited" | "issues" | "consent">>(
      url.value + "/" + room.value!.id + "/preview",
      { method: "POST", body: JSON.stringify(profiles), signal },
    );
  }

  watch(project, () => {
    history.value = [];
    void open();
  }, { immediate: true });
  onBeforeUnmount(reset);
  return { room, history, error, loading, disconnected, open, send, preview };
}
