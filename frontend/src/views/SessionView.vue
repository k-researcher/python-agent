<script setup lang="ts">
// Session detail view (/s/:id) — header, ChatTimeline, Composer.
// Owns the session lifecycle: opens the store on mount/id change,
// forwards send/stop to the session store, converts store timeline
// items to the chat component contract via typed adapters.

import { computed, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { useSessionStore } from "../stores/session";
import { useAppStore } from "../stores/app";
import ChatTimeline from "../components/chat/ChatTimeline.vue";
import Composer from "../components/chat/Composer.vue";
import AgentSettings from "../components/chat/AgentSettings.vue";
import type { ChatPreferences } from "../api/types";
import type { RejectPayload, SendPayload } from "../components/chat/types";
import { toUpload } from "../components/chat/attachments";
import { toChatTimelineItems, toModelOptions } from "../uiAdapters";
import { sessionStatusLabel, stopReasonText } from "../components/layout/status";
import { MODE_LABELS, SESSION_MODES, modeLabel as resolveModeLabel, type SessionMode } from "../modes";

const props = defineProps<{ id: string }>();
const route = useRoute();
const router = useRouter();
const sessionStore = useSessionStore();
const appStore = useAppStore();

const isOpening = ref(true);
const openError = ref("");
const sendError = ref("");
const isSending = ref(false);
const saving = ref<ChatPreferences | null>(null);
const isChangingModel = ref(false);
const modelError = ref("");

let openSeq = 0;

// Draft storage key per session; becomes a fresh key after a failed send so the
// Composer remounts/re-reads the restored text.
const draftKey = ref(`draft:${props.id}`);
const composer = ref<InstanceType<typeof Composer> | null>(null);
let draftRetryCounter = 0;

function restoreDraft(text: string): void {
  draftRetryCounter += 1;
  const key = `draft:${props.id}:r${draftRetryCounter}`;
  try {
    window.localStorage.setItem(key, text);
  } catch {
    // storage unavailable — the composer just starts empty
  }
  draftKey.value = key;
}

function clearDraft(): void {
  try {
    window.localStorage.removeItem(draftKey.value);
  } catch {
    // ignore storage write failures
  }
}

watch(
  () => props.id,
  (id) => {
    if (id) {
      draftKey.value = `draft:${id}`;
      draftRetryCounter = 0;
    }
  },
);

// Session header data
const session = computed(() => sessionStore.session);
const waitingChildren = computed(() => sessionStore.children.filter(
  child => child.status === "awaiting_confirmation",
));
const timelineItems = computed(() => toChatTimelineItems(sessionStore.timeline));
const external = computed(() => !!session.value?.engine_profile);
const stopReason = computed(() => session.value?.status === "stopped" ? stopReasonText(session.value.error_code) : "");
const modelAvailable = computed(() => external.value || !!appStore.config?.llm_profiles.some(
  model => model.name === session.value?.llm_profile && model.configured,
));
const modelLabel = computed(() => {
  if (external.value) return `Внешний агент · ${session.value?.engine_profile}`;
  const profile = appStore.config?.llm_profiles.find((model) => model.name === session.value?.llm_profile);
  return profile ? `${profile.name} · ${profile.model}` : session.value?.llm_profile ?? "По умолчанию";
});
// The current model stays in the list even when it is off, so the select shows it.
const modelOptions = computed(() => {
  const options = toModelOptions(appStore.config).map(option => ({ ...option, disabled: false }));
  const current = session.value?.llm_profile;
  if (current && !options.some(option => option.id === current)) {
    options.unshift({ id: current, label: `${current} · недоступна`, disabled: true });
  }
  return options;
});
const pendingMode = computed(() => session.value?.configuration?.pending_mode);
const selectedMode = computed(() => saving.value?.mode
  ?? (typeof pendingMode.value === "string" ? pendingMode.value : session.value?.mode));
const modeLabel = computed(() => resolveModeLabel(selectedMode.value));
const engineHealthLabel = computed(() => {
  const health = session.value?.engine_state?.health;
  if (health?.diagnostic) return health.diagnostic;
  if (["available", "ready"].includes(health?.status ?? "")) return "Внешний агент доступен";
  if (health?.status === "unknown") return "Состояние внешнего агента не проверено";
  return "engine недоступен";
});
const engineUsage = computed(() => session.value?.engine_state?.usage);
const modelSummary = computed(() => external.value ? modelLabel.value : appStore.config?.llm_profiles.find((model) => model.name === session.value?.llm_profile)?.model ?? session.value?.llm_profile ?? "По умолчанию");

const busy = computed(() => {
  if (isSending.value) return true;
  const status = session.value?.status;
  if (!status) return false;
  return ["pending", "running", "awaiting_confirmation", "starting"].includes(status);
});

const efforts = computed<string[]>(() => {
  if (external.value) return [];
  const profile = appStore.config?.llm_profiles.find(
    (p) => p.name === session.value?.llm_profile,
  );
  return [...new Set(["auto", ...(profile?.reasoning_efforts ?? [])])];
});

const selectedEffort = computed(() => {
  const model = appStore.config?.llm_profiles.find(p => p.name === session.value?.llm_profile);
  const value = saving.value?.reasoning_effort ?? session.value?.configuration?.reasoning_effort
    ?? model?.default_reasoning_effort;
  return typeof value === "string" && efforts.value.includes(value) ? value : "auto";
});
const manualProfiles = computed(() => appStore.config?.llm_profiles
  .filter(p => p.configured && p.available !== "failed" && p.reasoning_efforts?.some(level => level !== "auto"))
  .map(p => p.name).join(", "));

async function savePreferences(patch: ChatPreferences) {
  if (saving.value || isSending.value || external.value || isChangingModel.value) return;
  const seq = openSeq;
  saving.value = patch;
  modelError.value = "";
  try {
    await sessionStore.setPreferences(patch);
  } catch (cause) {
    if (seq === openSeq) modelError.value = cause instanceof Error ? cause.message : String(cause);
  } finally {
    if (seq === openSeq) saving.value = null;
  }
}

function handleRouteChange(id: string): void {
  saving.value = null;
  modelError.value = "";
  const seq = ++openSeq;
  isOpening.value = true;
  openError.value = "";
  sendError.value = "";

  // Only trust an already-loaded store when BOTH the sessionId and the loaded
  // session.id match the requested id. A matching sessionId alone is not enough:
  // after a failed open the store may still point at a previous session's id
  // while carrying stale data, and we must not show that old session (A) for B.
  const current = sessionStore.session;
  if (sessionStore.sessionId === id && current?.id === id) {
    isOpening.value = false;
    return;
  }

  sessionStore
    .open(id)
    .catch((cause) => {
      if (seq !== openSeq) return; // superseded by a newer route
      openError.value = cause instanceof Error ? cause.message : String(cause);
    })
    .finally(() => {
      // Even on success, verify the opened session really matches the requested
      // id before hiding the loading state (guards against a stale session).
      if (seq !== openSeq) return;
      if (sessionStore.sessionId !== id || sessionStore.session?.id !== id) {
        if (!openError.value) openError.value = "Не удалось открыть сессию.";
      }
      isOpening.value = false;
    });
}

watch(
  () => props.id,
  (id) => {
    if (id) handleRouteChange(id);
  },
  { immediate: true },
);

async function onSend(payload: SendPayload): Promise<void> {
  // Guard against a double POST: keep the composer busy for the whole call.
  if (isSending.value) return;
  if (!modelAvailable.value) return;
  isSending.value = true;
  sendError.value = "";
  // Composer clears its own text + draft on emit, so the payload must be saved
  // here before the HTTP call to restore it if the request fails.
  const pendingText = payload.text;
  const id = props.id;
  try {
    await sessionStore.send(pendingText, undefined, toUpload(payload.files));
    if (props.id !== id) return;
    clearDraft();
  } catch (cause) {
    if (props.id !== id) return;
    sendError.value = cause instanceof Error ? cause.message : String(cause);
    // Restore the lost text into the composer via a fresh draft key (remount).
    restoreDraft(pendingText);
    composer.value?.restoreFiles(payload.files);
  } finally {
    isSending.value = false;
  }
}

async function onStop(): Promise<void> {
  try {
    await sessionStore.stop();
  } catch (cause) {
    sendError.value = cause instanceof Error ? cause.message : String(cause);
  }
}

async function onApprove(approvalId: string): Promise<void> {
  try {
    await sessionStore.resolve(approvalId, "approve");
  } catch (cause) {
    sendError.value = cause instanceof Error ? cause.message : String(cause);
  }
}

async function onReject(payload: RejectPayload): Promise<void> {
  try {
    await sessionStore.resolve(payload.approvalId, "reject", payload.comment || undefined);
  } catch (cause) {
    sendError.value = cause instanceof Error ? cause.message : String(cause);
  }
}

async function onModelChange(event: Event): Promise<void> {
  const select = event.target as HTMLSelectElement;
  const wanted = select.value;
  const current = session.value?.llm_profile ?? "";
  if (!wanted || wanted === current || isChangingModel.value) return;
  isChangingModel.value = true;
  modelError.value = "";
  try {
    await sessionStore.setModel(wanted);
  } catch (cause) {
    select.value = current;
    modelError.value = cause instanceof Error ? cause.message : String(cause);
  } finally {
    isChangingModel.value = false;
  }
}

function onOpenChild(id: string): void {
  void router.push(`/s/${id}`);
}
</script>

<template>
  <div class="session-view">
    <template v-if="!isOpening && session && session.id === props.id">
      <header class="session-header">
        <div class="session-heading">
        <h1 class="session-title" :title="session.title" data-testid="session-title">{{ session.title }}</h1>
        <AgentSettings
          controls-id="session-agent-controls"
          :model-label="modelSummary"
          :role-label="modeLabel"
          :effort="selectedEffort"
          :external="external"
        />
        </div>
        <div class="session-meta">
          <span class="session-status status-pill" :data-status="session.status" data-testid="session-status">{{ sessionStatusLabel(session.status) }}</span>
        </div>
        <p v-if="external" data-testid="engine-health">{{ engineHealthLabel }}</p>
        <p v-if="external && engineUsage" data-testid="engine-usage">
          Вход: {{ engineUsage.input_tokens ?? "неизвестно" }} ·
          Выход: {{ engineUsage.output_tokens ?? "неизвестно" }} ·
          Кэш: {{ engineUsage.cache_tokens ?? "неизвестно" }} ·
          Стоимость: {{ engineUsage.reported_cost ?? "неизвестна" }}{{ engineUsage.estimated_cost && engineUsage.reported_cost != null ? " (оценка)" : "" }}
        </p>
        <p v-if="session.error" class="session-error" data-testid="session-error">
          {{ session.error }}
        </p>
        <p v-if="stopReason" class="session-notice" role="status" data-testid="session-stop-reason">
          {{ stopReason }}
          <button v-if="session.error_code === 'cost_unknown'" type="button" @click="router.push({ name: 'settings-models' })">
            Настроить модели
          </button>
        </p>
      </header>

      <div v-if="waitingChildren.length" class="child-waiting" role="status" data-testid="child-waiting">
        <p>Дочерние агенты ждут вашего подтверждения. Откройте запрос и проверьте действие.</p>
        <button v-for="child in waitingChildren" :key="child.id" type="button"
          class="child-waiting__link" @click="onOpenChild(child.id)">
          Открыть запрос: {{ child.title }}
        </button>
      </div>
      <button v-if="session.parent_id" type="button" class="parent-link"
        data-testid="parent-session" @click="onOpenChild(session.parent_id)">
        К родительской сессии
      </button>

      <ChatTimeline
        v-if="timelineItems.length > 0 || sessionStore.streaming"
        :items="timelineItems"
        data-testid="chat-timeline"
        @approve="onApprove"
        @reject="onReject"
      />
      <p v-else class="session-empty" data-testid="session-empty">
        Сообщений пока нет — начните диалог.
      </p>

      <p v-if="sendError" class="session-error" data-testid="send-error">{{ sendError }}</p>
      <p v-if="modelError" class="session-error" role="alert" data-testid="session-model-error">{{ modelError }}</p>
      <p v-if="!modelAvailable" class="session-error" data-testid="session-model-unavailable">
        Модель этой сессии отключена или удалена. История сохранена.
        Выберите другую модель ниже, чтобы продолжить.
        <button type="button" @click="router.push({ name: 'settings-models' })">Настроить модели</button>
      </p>

      <Composer
        ref="composer"
        :busy="busy"
        :disabled="!modelAvailable || !!saving"
        :draft-key="draftKey"
        :efforts="efforts"
        :selected-effort="selectedEffort"
        :effort-locked="isSending || isChangingModel || !!saving || efforts.length < 2"
        controls-target="#session-agent-controls"
        placeholder="Продолжить диалог…"
        @send="onSend"
        @stop="onStop"
        @update:effort="savePreferences({ reasoning_effort: $event })"
      >
        <template #options>
          <div v-if="external" class="agent-control" title="Внешний агент задаётся при создании сессии">
            <span>Внешний агент</span>
            <span class="agent-value" data-testid="session-profile">{{ modelLabel }}</span>
          </div>
          <label v-else class="agent-control" title="Новая модель отвечает со следующего сообщения">
            <span>Модель</span>
            <select
              :value="session.llm_profile ?? ''"
              :disabled="busy || isChangingModel || !!saving || modelOptions.length === 0"
              aria-label="Модель сессии"
              data-testid="session-model-select"
              @change="onModelChange"
            >
              <option v-for="option in modelOptions" :key="option.id" :value="option.id" :disabled="option.disabled">
                {{ option.label }}
              </option>
            </select>
          </label>
          <div v-if="external || session.parent_id" class="agent-control" title="Роль задана при запуске">
            <span>Роль</span>
            <span class="agent-value" data-testid="session-mode">{{ modeLabel }}</span>
          </div>
          <label v-else class="agent-control">
            <span>Роль</span>
            <select
              :value="selectedMode"
              :disabled="isSending || isChangingModel || !!saving"
              aria-label="Роль агента"
              data-testid="session-mode-select"
              @change="savePreferences({ mode: ($event.target as HTMLSelectElement).value as SessionMode })"
            >
              <option v-for="mode in SESSION_MODES" :key="mode" :value="mode">{{ MODE_LABELS[mode] }}</option>
            </select>
          </label>
        </template>
        <template v-if="!external" #settings-note>
          <small class="preferences-note" role="status">
            <template v-if="saving">Сохраняю…</template>
            <template v-else-if="pendingMode">Роль изменится после завершения текущего шага.</template>
            <template v-else-if="busy">Изменения действуют со следующего запроса к модели.</template>
            <template v-else>Настройки сохраняются в этом чате.</template>
            <template v-if="efforts.length === 1">
              У модели нет ручного выбора уровня рассуждений.
              <template v-if="manualProfiles">Доступен у профилей {{ manualProfiles }}.</template>
            </template>
          </small>
        </template>
      </Composer>
    </template>

    <p v-else-if="isOpening" class="session-loading" data-testid="session-loading">
      Загрузка сессии…
    </p>

    <p v-else-if="openError" class="session-error session-error--open" data-testid="open-error">
      {{ openError }}
      <button
        type="button"
        class="open-retry ui-btn ui-btn--small ui-btn--outlined ui-btn--danger"
        data-testid="open-retry"
        @click="handleRouteChange(props.id)"
      >
        Повторить
      </button>
    </p>
  </div>
</template>

<style scoped>
.session-view {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}

.preferences-note {
  flex-basis: 100%;
  color: var(--text-muted);
  font-size: 0.75rem;
  line-height: 1.4;
}

.session-header {
  padding: 12px 16px 4px;
  border-bottom: 1px solid var(--border);
}

.child-waiting {
  flex-shrink: 0;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
}
.child-waiting p { margin: 0 0 6px; }
.child-waiting__link, .parent-link {
  display: block;
  max-width: 100%;
  padding: 6px 0;
  border: 0;
  background: transparent;
  color: var(--text);
  text-align: left;
  text-decoration: underline;
  overflow-wrap: anywhere;
  cursor: pointer;
}
.parent-link { margin: 0 16px; flex-shrink: 0; }

.session-heading {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 16px;
}

.session-title {
  flex: 1 1 12rem;
  max-width: 100%;
  font-size: 16px;
  font-weight: 650;
  margin: 0;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.session-meta {
  display: flex;
  gap: 8px;
  margin-top: 4px;
  font-size: 12px;
  color: var(--text-muted);
}

.session-status[data-status="running"] {
  --status-color: var(--info);
}

.session-status[data-status="awaiting_confirmation"] {
  --status-color: var(--warning);
}

.session-status[data-status="completed"] {
  --status-color: var(--success);
}

.session-status[data-status="error"] {
  --status-color: var(--danger);
}

.session-error {
  margin: 8px 16px;
  padding: 8px 12px;
  border: 1px solid color-mix(in srgb, var(--danger) 45%, transparent);
  border-radius: var(--radius);
  background: color-mix(in srgb, var(--danger) 8%, transparent);
  color: var(--danger);
  font-size: 13px;
}

.session-notice {
  margin: 8px 16px;
  padding: 8px 12px;
  border: 1px solid color-mix(in srgb, var(--warning) 45%, transparent);
  border-radius: var(--radius);
  background: color-mix(in srgb, var(--warning) 8%, transparent);
  color: var(--text);
  font-size: 13px;
}

.session-error--open {
  display: flex;
  align-items: center;
  gap: 10px;
}

.open-retry {
  margin-left: 8px;
}

.session-loading,
.session-empty {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 24px 16px;
  text-align: center;
  color: var(--text-muted);
  font-size: 14px;
}

.agent-value {
  min-width: 0;
  max-width: 260px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text);
}
</style>
