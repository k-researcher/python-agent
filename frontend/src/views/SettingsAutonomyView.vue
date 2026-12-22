<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api, request } from "../api/client";
import type { Project } from "../api/types";
import SettingsHeader from "../components/settings/SettingsHeader.vue";
import ToggleSwitch from "../components/settings/ToggleSwitch.vue";

const actions = [
  ["read", "Чтение и поиск"],
  ["edit", "Новые файлы и точечные правки"],
  ["checks", "Проверки проекта в изоляции"],
  ["git_read", "Просмотр изменений и истории Git"],
  ["overwrite", "Перезапись и массовые замены"],
  ["delete", "Удаление файлов"],
  ["git_index", "Индекс Git · отдельные файлы"],
  ["git_bulk", "Массовая подготовка индекса Git"],
  ["commit", "Создание коммита"],
  ["history", "Слияние и изменение истории Git"],
  ["git_reset", "Жёсткий сброс и очистка Git"],
  ["push", "Отправка изменений в Git"],
  ["shell", "Остальные команды терминала"],
  ["external", "Внешние инструменты, сеть и базы данных"],
  ["child", "Запуск дочернего агента"],
] as const;
type Rule = typeof actions[number][0];
type Rules = Record<Rule, "allow" | "ask" | "deny"> & { enabled: boolean; revision: string; blocked_programs?: string[] };
type History = { tool: string; decision: "allow" | "ask" | "deny"; status: string; created_at: string };
const labels = { allow: "Разрешено", ask: "С подтверждением", deny: "Запрещено" };
const states: Record<string, string> = {
  completed: "Выполнено", error: "Ошибка", rejected: "Отклонено",
  awaiting_confirmation: "Ждёт решения", running: "В работе", pending: "В очереди", cancelled: "Отменено",
};
const history = ref<History[]>([]);
const programs = ref("");

async function loadHistory() {
  const key = url.value;
  try {
    const items = await request<History[]>(key + "/history");
    if (url.value === key) history.value = items;
  } catch (cause) { if (url.value === key) error.value = String(cause); }
}
const projects = ref<Project[]>([]);
const projectId = ref("");
const project = computed(() => projects.value.find(item => item.id === projectId.value));
const url = computed(() => "/api/projects/" + encodeURIComponent(projectId.value) + "/autonomy");
const rules = ref<Rules>();
const busy = ref(false);
const error = ref("");
const notice = ref("");
const stopping = ref(false);

async function load(id: string) {
  projectId.value = id;
  stopping.value = false;
  notice.value = error.value = "";
  history.value = [];
  rules.value = undefined;
  if (!id) return;
  busy.value = true;
  try {
    rules.value = await request<Rules>(url.value);
    programs.value = (rules.value.blocked_programs ?? []).join(", ");
  } catch (cause) {
    error.value = String(cause);
  } finally {
    busy.value = false;
  }
}

onMounted(async () => {
  try {
    projects.value = await api.projects();
    if (projects.value.length === 1) await load(projects.value[0].id);
  } catch (cause) { error.value = String(cause); }
});

async function save(key: Rule | "enabled" | "blocked_programs", value: string | boolean | string[]) {
  if (!rules.value || busy.value) return;
  const previous = rules.value;
  busy.value = true;
  notice.value = error.value = "";
  try {
    rules.value = await request<Rules>(url.value, {
      method: "PUT", body: JSON.stringify({ ...previous, [key]: value }),
    });
    programs.value = (rules.value.blocked_programs ?? []).join(", ");
    notice.value = "Правила сохранены";
  } catch (cause) {
    await load(projectId.value);
    error.value = "Изменение не сохранено. " + String(cause);
  } finally { busy.value = false; }
}

async function stop() {
  if (busy.value) return;
  busy.value = true;
  notice.value = error.value = "";
  try {
    const result = await request<{ requested: number }>(url.value + "/stop", { method: "POST" });
    notice.value = "Запрошена остановка сессий — " + result.requested;
    stopping.value = false;
  } catch (cause) { error.value = String(cause); }
  finally { busy.value = false; }
}
</script>

<template>
  <section class="ui-page">
    <SettingsHeader title="Права агента" />
    <label class="ui-field picker">
      <span class="ui-field__label">Проект</span>
      <select class="ui-input" :value="projectId" :disabled="busy"
        @change="load(($event.target as HTMLSelectElement).value)">
        <option value="" disabled>Выберите проект</option>
        <option v-for="entry in projects" :key="entry.id" :value="entry.id">{{ entry.name }}</option>
      </select>
      <span class="ui-field__help path">{{ project?.root_path }}</span>
    </label>
    <p v-if="error" role="alert">{{ error }}</p>
    <template v-if="rules">
      <section class="ui-card">
        <div class="row">
          <strong>Автономный режим</strong>
          <ToggleSwitch :model-value="rules.enabled" label="Автономный режим" :disabled="busy"
            @update:model-value="save('enabled', $event)" />
        </div>
        <p class="ui-hint" v-if="rules.enabled">
          Изменения применяются сразу ко всем сессиям встроенного агента в этом проекте, включая дочерние.
          Защищённые файлы и пути за пределами проекта закрыты.
        </p>
        <p class="ui-hint" v-else>Обычный режим. Агент запрашивает подтверждение перед записью и запуском команд, кроме доверенных операций чтения.</p>
      </section>
      <div class="feedback" role="status">{{ notice }}</div>
      <section class="ui-card" v-if="rules.enabled">
        <label v-for="[key, title] in actions" :key="key" class="row rule">
          <span>{{ title }}</span>
          <select class="ui-input" :value="rules[key]" :disabled="busy" :aria-label="title"
            @change="save(key, ($event.target as HTMLSelectElement).value)">
            <option value="allow">Разрешить</option>
            <option value="ask">Спрашивать</option>
            <option value="deny">Запретить</option>
          </select>
        </label>
        <form class="row rule" @submit.prevent="save('blocked_programs', programs.split(/[,\s]+/).filter(Boolean))">
          <label class="ui-field">Запретить прямой запуск программ
            <input class="ui-input" v-model="programs" placeholder="Например, ssh, curl" :disabled="busy" />
          </label>
          <button class="ui-btn ui-btn--tonal" :disabled="busy">Сохранить список</button>
        </form>
        <p class="ui-hint">Разрешения действуют в пределах системной изоляции. Для отправки в Git нужен сетевой доступ на сервере.</p>
      </section>
      <details v-if="rules.enabled" class="ui-card" :key="projectId" @toggle="($event.target as HTMLDetailsElement).open && loadHistory()">
        <summary>Последние действия</summary>
        <p v-if="!history.length" class="ui-hint">Пока нет записей</p>
        <div v-for="(entry, i) in history" :key="i" class="row rule">
          <span>{{ new Date(entry.created_at).toLocaleString() }} · {{ entry.tool }}</span>
          <span>{{ labels[entry.decision] }} · {{ states[entry.status] ?? entry.status }}</span>
        </div>
      </details>
      <section class="stop">
        <button v-if="!stopping" type="button" class="ui-btn ui-btn--danger" @click="stopping = true">Остановить задачи проекта</button>
        <template v-else>
          <span>Остановить все активные сессии проекта «{{ project?.name }}»?</span>
          <button type="button" class="ui-btn ui-btn--text" :disabled="busy" @click="stopping = false">Отмена</button>
          <button type="button" class="ui-btn ui-btn--danger" :disabled="busy" @click="stop">Остановить</button>
        </template>
      </section>
    </template>
  </section>
</template>

<style scoped>
summary { cursor: pointer; }
form .ui-field { flex: 1; }
form.rule { flex-wrap: wrap; }
form.rule input { width: 100%; }
.picker { margin: 22px 0 16px; }
.path { overflow-wrap: anywhere; }
.row, .stop { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.rule { padding: 10px 0; font-size: 14px; }
.rule + .rule { border-top: 1px solid var(--border); }
.rule select { flex: 0 0 158px; width: 158px; }
.feedback { min-height: 26px; font-size: 12px; padding: 4px 0; color: var(--text-muted); }
.stop { margin-top: 18px; flex-wrap: wrap; justify-content: flex-end; }
.ui-hint { margin: 8px 0 0; }
[role=alert] { color: var(--danger); }
@media (max-width: 480px) {
  .rule { flex-direction: column; align-items: stretch; gap: 6px; }
  .rule select { flex: auto; width: 100%; }
}
</style>
