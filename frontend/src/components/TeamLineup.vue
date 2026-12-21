<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import { Pencil, Plus, X } from "lucide-vue-next";
import { ApiError, request } from "../api/client";
import type { PublicConfig } from "../api/types";
import { classic, reserved, type Lineup, type Member, type ProjectRole } from "../composables/useTeam";

const props = defineProps<{
  projectId: string;
  models: PublicConfig["llm_profiles"];
  titles?: Record<string, string>;
}>();
const team = defineModel<Lineup>({ required: true });
const roles = ref<ProjectRole[]>([]);
const name = ref("");
const prompt = ref("");
const editing = ref<ProjectRole>();
const issue = ref("");
const saving = ref(false);
const input = ref<HTMLInputElement>();
const controller = new AbortController();
const url = "/api/projects/" + encodeURIComponent(props.projectId) + "/team/roles";
let serial = Math.max(0, ...team.value.members.map(m => Number(m.id.slice(1))));
const writer = computed(() => team.value.members.find(m => m.id === team.value.writer));
const reviewers = computed(() => team.value.members.filter(m =>
  writer.value && m.profile !== writer.value.profile));
const minSteps = computed(() => team.value.members.length + reserved(team.value));

function report(error: unknown) {
  issue.value = error instanceof ApiError ? error.message : "Не удалось загрузить роли. Обновите страницу.";
}
onMounted(async () => {
  try {
    roles.value = await request<ProjectRole[]>(url, { signal: controller.signal });
  } catch (error) { report(error); }
});
onBeforeUnmount(() => controller.abort());

function assigned(m: Member) {
  return roles.value.find(r => r.id === m.role && r.version === m.version);
}
function title(m: Member) {
  return assigned(m)?.name ?? props.titles?.[m.id] ?? m.role;
}
function choose(m: Member, value: string) {
  const role = roles.value.find(r => r.id === value);
  if (role) Object.assign(m, { role: role.id, version: role.version });
}
function checkReviewer() {
  if (!reviewers.value.some(m => m.id === team.value.reviewer)) team.value.reviewer = null;
}
function add(role = roles.value[0]) {
  if (!role) return;
  team.value.members.push({ id: "m" + ++serial, role: role.id, version: role.version,
    profile: props.models[0]?.name ?? "" });
}
function remove(m: Member) {
  team.value.members = team.value.members.filter(item => item.id !== m.id);
  if (team.value.writer === m.id) team.value.writer = null;
  checkReviewer();
}
function reset() {
  const [a, b, c] = props.models;
  team.value = classic({ analyst: a?.name ?? "", critic: b?.name ?? "", lead: c?.name ?? a?.name ?? "" });
  serial = Math.max(serial, 3);
  checkReviewer();
}
async function edit(role?: ProjectRole) {
  editing.value = role?.builtin ? undefined : role;
  name.value = role?.builtin ? "" : role?.name ?? "";
  prompt.value = role?.instruction ?? "";
  issue.value = "";
  await nextTick();
  input.value?.focus();
}
async function save(include: boolean) {
  if (saving.value || !name.value.trim() || !prompt.value.trim()) return;
  const current = editing.value;
  saving.value = true;
  issue.value = "";
  try {
    const role = await request<ProjectRole>(current ? url + "/" + current.id : url, {
      method: current ? "PUT" : "POST", signal: controller.signal,
      body: JSON.stringify({ name: name.value.trim(), instruction: prompt.value.trim(), version: current?.version }),
    });
    if (controller.signal.aborted) return;
    roles.value = [...roles.value.filter(r => r.id !== role.id), role];
    if (current) for (const m of team.value.members) {
      if (m.role === role.id && m.version === current.version) m.version = role.version;
    }
    if (include) add(role);
    editing.value = role;
    name.value = role.name;
    prompt.value = role.instruction;
  } catch (error) { report(error); }
  finally { saving.value = false; }
}
</script>

<template>
  <div class="lineup">
    <div class="panel">
      <div class="bar">
        <h3>Участники · {{ team.members.length }}</h3>
        <button type="button" class="ui-btn ui-btn--outlined" :disabled="!roles.length" @click="add()">
          <Plus :size="16" /> Добавить участника
        </button>
      </div>
      <div class="row headings"><span>Роль</span><span>Модель</span></div>
      <div v-for="m in team.members" :key="m.id" class="row">
        <select class="ui-input" :aria-label="'Роль ' + m.id" :value="assigned(m)?.id ?? ''"
          @change="choose(m, ($event.target as HTMLSelectElement).value)">
          <option v-if="!assigned(m)" value="" disabled>{{ title(m) }} · версия {{ m.version }}</option>
          <option v-for="role in roles" :key="role.id" :value="role.id">{{ role.name }}</option>
        </select>
        <select v-model="m.profile" class="ui-input" :aria-label="'Модель ' + m.id" @change="checkReviewer">
          <option v-if="!models.some(p => p.name === m.profile)" :value="m.profile" disabled>
            {{ m.profile || 'Выберите модель' }}
          </option>
          <option v-for="p in models" :key="p.name" :value="p.name">{{ p.name }} · {{ p.model }}</option>
        </select>
        <button type="button" class="icon" :disabled="!assigned(m)" :aria-label="'Изменить роль ' + m.id"
          :title="assigned(m)?.builtin ? 'Создать свою роль на основе этой' : 'Изменить роль'" @click="edit(assigned(m))">
          <Pencil :size="16" />
        </button>
        <button type="button" class="icon" :aria-label="'Убрать участника ' + m.id" @click="remove(m)"><X :size="17" /></button>
      </div>
      <div class="bar">
        <button type="button" class="link" @click="edit()"><Plus :size="16" /> Создать роль</button>
        <button type="button" class="link" @click="reset">Классическая тройка</button>
      </div>
      <h3 class="finish">Завершение обсуждения</h3>
      <label class="ui-field">Кто подготовит итог
        <select v-model="team.writer" class="ui-input" @change="checkReviewer">
          <option :value="null">Только обсуждение</option>
          <option v-for="m in team.members" :key="m.id" :value="m.id">{{ title(m) }} · {{ m.profile }} · {{ m.id }}</option>
        </select>
      </label>
      <label class="ui-field">Кто проверит итог
        <select v-model="team.reviewer" class="ui-input" :disabled="!writer">
          <option :value="null">Без отдельной проверки</option>
          <option v-for="m in reviewers" :key="m.id" :value="m.id">{{ title(m) }} · {{ m.profile }} · {{ m.id }}</option>
        </select>
      </label>
      <small>Минимум шагов — {{ minSteps }}. Из них на завершение — {{ reserved(team) }}.</small>
    </div>
    <form class="panel" @submit.prevent="save(true)">
      <div class="bar"><h3>{{ editing ? 'Изменение роли' : 'Новая роль' }}</h3><small>Библиотека проекта</small></div>
      <label class="ui-field">Название роли
        <input ref="input" v-model="name" class="ui-input" maxlength="60" required placeholder="Например, логист" />
      </label>
      <label class="ui-field">Системная инструкция
        <textarea v-model="prompt" class="ui-input" rows="6" required maxlength="4000"
          placeholder="Опишите задачи и критерии оценки для участника" />
      </label>
      <small>Инструкцию получат участники с этой ролью. Доступ к файлам и командам закрыт. Не указывайте секреты.</small>
      <div class="bar">
        <button type="button" class="ui-btn ui-btn--outlined" :disabled="saving || !name.trim() || !prompt.trim()" @click="save(false)">Сохранить</button>
        <button class="ui-btn ui-btn--filled" :disabled="saving || !name.trim() || !prompt.trim()">Сохранить и добавить</button>
      </div>
      <p v-if="issue" role="alert">{{ issue }}</p>
    </form>
  </div>
</template>

<style scoped>
.lineup { display:grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap:14px; align-items:start; }
.panel { display:grid; grid-template-columns:minmax(0,1fr); gap:12px; min-width:0; border:1px solid var(--border); padding:16px; background:var(--surface); border-radius:var(--radius-lg); }
.bar, .link, .icon { display:flex; align-items:center; gap:6px; }
.bar { flex-wrap:wrap; justify-content:space-between; }
.row { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr) 32px 32px; align-items:center; gap:6px; }
.icon,.link { color:var(--accent); cursor:pointer; border:0; background:transparent; font-weight:600; min-height:36px; padding:0; justify-content:center; }
.icon:hover,.link:hover { background:var(--bg-subtle); border-radius:var(--radius); }
.finish { padding-top:12px; border-top:1px solid var(--border); }
h3 { font-size:16px; }
.headings,small { font-size:13px; color:var(--text-muted); }
[role=alert] { color:var(--danger); }
.ui-input,.ui-field { width:100%; min-width:0; }
.ui-input { min-height:40px; text-overflow:ellipsis; }
@container (max-width: 710px) { .lineup { grid-template-columns:minmax(0,1fr); } }
@container (max-width: 520px) {
  .panel { padding:10px; }
  .row { grid-template-columns:minmax(0,1fr) 34px; padding-bottom:10px; border-bottom:1px solid var(--border); }
  .row select { grid-column:1; }
  .row button { grid-column:2; }
  .row button:first-of-type { grid-row:1; }
  .row button:last-of-type { grid-row:2; }
  .headings { display:none; }
}
</style>
