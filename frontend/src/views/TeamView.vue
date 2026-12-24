<script setup lang="ts">
import { computed, ref, watch } from "vue";
import {
  ArrowRight, CheckCheck, Compass, MessageCircle, Plus, RefreshCw, Search,
  Send, ShieldCheck, Square,
} from "lucide-vue-next";
import { plural } from "../components/chat/reasoning";
import MarkdownView from "../components/chat/MarkdownView.vue";
import TeamInput from "../components/TeamInput.vue";
import TeamLineup from "../components/TeamLineup.vue";
import {
  classic, entryLabel, finalAnswerOf, reserved, roundOf, stages, timelineOf, useTeam, type Lineup,
  type Entry, type Profiles, type Role, type Source,
} from "../composables/useTeam";
import { useAppStore } from "../stores/app";

const props = defineProps<{ projectId: string }>();
const app = useAppStore();
const project = computed(() => app.projects.find((p) => p.id === props.projectId));
const enabled = computed(() => app.config?.team_enabled && project.value);
const { history, room, open, error, send, preview, loading, disconnected } =
  useTeam(() => enabled.value ? props.projectId : null);
const original = [
  { key: "analyst", icon: Search, title: "Аналитик", job: "Предлагает решение" },
  { key: "critic", icon: ShieldCheck, title: "Критик", job: "Ищет контрпример" },
  { key: "lead", icon: Compass, title: "Ведущий", job: "Собирает итог" },
] as const;
const roles = computed(() => {
  const current = room.value;
  if (!current?.lineup) return original;
  return current.lineup.members.map(({ id }) => ({
    key: id, title: (current.titles?.[id] ?? "") + " · " + id, job: "",
    icon: id === current.lineup?.writer ? Compass : id === current.lineup?.reviewer ? ShieldCheck : Search,
  }));
});
const labels: Record<string, string> = {
  analysis: "Предложение", challenge: "Независимая проверка", draft: "Первый вариант",
  revision: "Исправленный вариант", review: "Проверка", recheck: "Повторная проверка",
  note: "Уточнение для ведущего", followup: "Продолжение", handoff: "Передача материалов",
  inspection:"Поиск по проекту", attempt:"Восстановление", fallback:"Резервная модель", resume:"Возобновление", applied:"Изменения",
  stop: "Остановка", error: "Ошибка", ready: "Вывод", limit: "Лимит обсуждения",
};
const verdicts = { accept: "Принято", revise: "Нужна правка", blocked: "Нужны данные" };
const mode = ref<"structured" | "dialogue">("structured");
const target = ref<Role | "all">("lead");
const goal = ref("");
const note = ref("");
const share = ref(false);
const picks = ref<Profiles>({ analyst: "", critic: "", lead: "" });
const lineup = ref<Lineup>(classic(picks.value));
const models = computed(() => (app.config?.llm_profiles ?? [])
  .filter((m) => m.configured && m.available !== "failed"
    && (!m.kind || ["openai", "openai_responses", "anthropic"].includes(m.kind))));
const selected = computed(() => mode.value === "dialogue"
  ? lineup.value.members.map(m => m.profile) : Object.values(picks.value));
const destinations = computed(() => [...new Set(models.value
  .filter((m) => selected.value.includes(m.name)).map((m) => m.destination))]);
const include = ref(true);
const access = ref<Source["access"]>("read");
const files = ref<Source[]>([]);
const noteFiles = ref<Source[]>([]);
const followFiles = ref<Source[]>([]);
const questionFiles = ref<Source[]>([]);
const preparing = ref(false);
const preparingNote = ref(false);
const preparingFollow = ref(false);
const preparingQuestion = ref(false);
const retryShare = ref(false);
const unlimited = computed(()=>selected.value.length>0 && selected.value.every(profile=>models.value.find(m=>m.name===profile)?.team_free));
function roster(profiles:Profiles, team?:Lineup|null) {
  return (team ? team.members.map(m=>({id:m.id,profile:m.profile})) :
    Object.entries(profiles).map(([id,profile])=>({id,profile}))).filter(m=>m.profile).map(m=>({
    ...m, title:roles.value.find(r=>r.key===m.id)?.title ?? m.id,
    model:models.value.find(model=>model.name===m.profile)?.model ?? m.profile,
  }));
}
const members = computed(()=>room.value ? roster(room.value.profiles,room.value.lineup)
  : roster(picks.value,mode.value==="dialogue" ? lineup.value : null));
const minutes = ref<number | null>(null);
const retries = ref(2);
const useFallback = ref(false);
const fallback = ref<Record<string,string>>({});
const allowFallback = ref(false);
const chosenFallback = computed(() => Object.fromEntries(
  Object.entries(fallback.value).filter(([,name])=>name && useFallback.value && unlimited.value)));
const fallbackHosts = computed(()=>[...new Set(models.value.filter(m=>
  Object.values(chosenFallback.value).includes(m.name)).map(m=>m.destination))]);
const fallbackReady = computed(()=>!useFallback.value || !unlimited.value ||
  (allowFallback.value && Object.keys(chosenFallback.value).length>0));
function alternatives(id:string) {
  const custom=mode.value==="dialogue";
  const check=custom ? lineup.value.reviewer : "critic";
  const independent=custom ? [lineup.value.writer] : ["analyst","lead"];
  const excluded=members.value.filter(m=>m.id===id || (id===check && independent.includes(m.id))
    || (independent.includes(id) && m.id===check));
  return models.value.filter(m=>m.team_free && !excluded.some(other=>other.profile===m.name));
}
watch([picks,lineup,mode,models,()=>props.projectId],()=>{
  useFallback.value=false;
  fallback.value={};
}, {deep:true});
watch([useFallback,fallback,goal,include,files,access,minutes,retries],()=>{
  allowFallback.value=false;
}, {deep:true});
watch([minutes,retries,useFallback,fallback,allowFallback],()=>{share.value=false;},{deep:true});
function attachments(list:Source[]) {
  return list.filter(f=>!f.path).map(({name,text})=>({name,text}));
}
const steps = computed(() => mode.value === "structured" ? 6 : selected.value.length ? Math.min(
  ...selected.value.map(name => models.value.find(m => m.name === name)?.team_dialogue_steps ?? 12),
) : 0);
const minimum = computed(() => lineup.value.members.length + reserved(lineup.value));
const valid = computed(() => {
  const { analyst, critic, lead } = picks.value;
  return !!app.config?.models_checksum && selected.value.length > 0 &&
    selected.value.every((name) => models.value.some((m) => m.name === name)) &&
    (mode.value === "dialogue" ? unlimited.value || minimum.value <= steps.value : critic !== analyst && critic !== lead);
});
const currentEvents = computed(() => room.value?.events.filter(
  (e) => roundOf(e) === (room.value?.round ?? 1)) ?? []);
const notes = computed(() => currentEvents.value.filter((e) => e.kind === "note").length);

function delivery(entry: Entry) {
  if (entry.kind !== "ask") return "";
  if (room.value?.events.some((e) => e.reply_to === entry.seq && e.kind === "peer_answer")) {
    return "Получен ответ";
  }
  return room.value?.status === "dialogue" && roundOf(entry) === room.value.round
    ? "Ожидает ответа" : "Без ответа";
}
const finalAnswer = computed(() => (room.value ? finalAnswerOf(room.value) : undefined));
const accessNames:Record<string,string> = {read:"Чтение", auto:"Автоматические правки",review:"Правки с просмотром"};
const autoTargets = computed(()=>[
  ...(room.value?.access ?? []).flatMap((a,i)=>a==="auto"?[i===0?project.value?.name:room.value?.directories?.[i-1]]:[]),
  ...(room.value?.copy_access ?? []).flatMap((a,i)=>a==="auto"?["копия "+(i+1)]:[]),
]);
const answerText = computed(()=> {
  const draft=finalAnswer.value;
  if (!draft || !draft.patches?.length || draft.patches.some(p=>p.error)) return draft?.text;
  return draft.text.replace(/(?:^|\n)```team-edit\s*\n[\s\S]+?\n```[ \t]*(?:\n|$)/,"\n").trim();
});
const patches = computed(()=>finalAnswer.value?.patches?.map((patch,index)=>({
  ...patch, index, result:room.value?.events.flatMap(e=>e.applied ?? []).find(e=>e.draft===finalAnswer.value?.seq && e.index===index),
})) ?? []);
function downloadCopy(text:string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text],{type:"text/plain;charset=utf-8"}));
  a.download="copy.txt";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
const timeline = computed(() => (room.value ? timelineOf(room.value) : []));
// A header opens each round. A room with one round shows no headers.
const rounds = computed(() => {
  const many = (room.value?.round ?? 1) > 1;
  return timeline.value.map((entry, index) => ({
    entry,
    opened: many && (index === 0 || roundOf(timeline.value[index - 1]) !== roundOf(entry)),
  }));
});
const label = (entry: Entry) => entryLabel(entry, labels);
const calls = computed(() => room.value?.events.filter((e) => "prompt_tokens" in e) ?? []);
const tokens = computed(() => {
  if (!calls.value.length || calls.value.some((e) => e.prompt_tokens == null || e.completion_tokens == null)) return null;
  return calls.value.reduce((total, e) => total + e.prompt_tokens! + e.completion_tokens!, 0);
});

const cost = computed(() => {
  if (!calls.value.length || calls.value.some((e) => e.cost_usd == null)) return null;
  return calls.value.reduce((total, e) => total + Number(e.cost_usd), 0)
    .toLocaleString("ru", { style: "currency", currency: "USD", maximumFractionDigits: 6 });
});

watch(() => project.value?.id, (id) => {
  if (id) app.selectedProjectId = id;
}, { immediate: true });
watch(models, (list) => {
  const [first, second, third] = list;
  picks.value = {
    analyst: first?.name ?? "", critic: second?.name ?? first?.name ?? "", lead: third?.name ?? first?.name ?? "",
  };
  lineup.value = classic(picks.value);
}, { immediate: true });
watch([picks, lineup, goal, mode, steps, unlimited, include, access, files], () => { share.value = false; }, { deep: true });
watch(() => props.projectId, () => {
  files.value=[]; include.value=true; access.value="read";
  goal.value = note.value = ""; share.value = false; lineup.value = classic(picks.value);
});
watch(() => room.value?.id, () => {
  follow.value = question.value = ""; note.value = ""; noteFiles.value=[]; followFiles.value=[];questionFiles.value=[];
  target.value = room.value?.mode === "dialogue" ? "all" : "lead";
});

function roleStatus(role: Role) {
  const current = room.value;
  if (!current) return original.find((r) => r.key === role)?.job;
  if (current.lineup) {
    if (role === current.lineup.writer) return "Автор итога";
    if (role === current.lineup.reviewer) return "Проверка итога";
    if (!current.active || current.status !== "dialogue") return "Участник";
  }
  if (current.status === "completed") {
    return role === "analyst" ? "Предложил решение" : role === "critic" ? "Принял ответ" : "Подготовил итог";
  }
  if (current.active) {
    if (current.status === "dialogue") {
      const pending = currentEvents.value.filter((e) => delivery(e) === "Ожидает ответа");
      if (pending.some((e) => e.to === role)) return "Получил вопрос";
      if (pending.some((e) => e.role === role)) return "Ждёт ответа";
      if (currentEvents.value.some((e) => e.role === role)) return "В обсуждении";
      return "Работает";
    }
    if (current.status === "parallel") {
      if (role === "lead") return "Ждёт материалы";
      return current.events.some((e) => e.role === role) ? "Ответ получен" : "Работает";
    }
    if (["draft", "revision"].includes(current.status) && role === "lead") return "Пишет ответ";
    if (["review", "recheck"].includes(current.status) && role === "critic") return "Проверяет";
  }
  if (current.status === "blocked" && role === "critic") return "Есть возражения";
  return current.events.some((e) => e.role === role) ? "Ответ получен" : "Нет ответа";
}

async function start() {
  if (!fallbackReady.value || preparing.value || !goal.value.trim() || !valid.value || !share.value) return;
  if (await send("start", {
    ...(mode.value === "dialogue" ? { lineup: lineup.value } : picks.value),
    mode: mode.value, steps: unlimited.value ? undefined : steps.value, unlimited: unlimited.value,
    recovery:{minutes:minutes.value || null,retries:retries.value,
      fallback:chosenFallback.value,allow_fallback:allowFallback.value && unlimited.value && useFallback.value},
    project_context:include.value, project_access:access.value,
    directories:files.value.filter(f=>f.path).map(f=>f.path),
    directory_access:files.value.filter(f=>f.path).map(f=>f.access),
    attachments:attachments(files.value),copy_access:files.value.filter(f=>!f.path).map(f=>f.access),
    goal: goal.value, revision: app.config?.models_checksum, share: true,
  })) { goal.value = ""; useFallback.value=false;fallback.value={};minutes.value=null;retries.value=2; files.value=[]; include.value=true; access.value="read"; }
}

function clarify() {
  if (!room.value) return;
  goal.value = room.value.goal.split("<attachment ")[0].trim();
  mode.value = room.value.mode ?? "structured";
  if (room.value.lineup) lineup.value = JSON.parse(JSON.stringify(room.value.lineup));
  else picks.value = { ...room.value.profiles };
  share.value = false;
  void open("");
}

async function addNote() {
  if (!preparingNote.value && note.value.trim() && await send("notes", { text: note.value, to: target.value, attachments:attachments(noteFiles.value) })) {note.value = "";noteFiles.value=[];}
}

const follow = ref("");
const followShare = ref(false);
const asked = ref<Role>("critic");
const question = ref("");
const questionShare = ref(false);
const host = (name: string) => models.value.find((m) => m.name === name)?.destination ?? "";
const proposed = ref<Profiles>({ analyst: "", critic: "", lead: "" });
const nextTeam = ref<Lineup>();
const changes = computed(() => roles.value
  .filter(({ key }) => proposed.value[key] !== room.value?.profiles[key])
  .map(({ key, title }) => title + " · " + room.value?.profiles[key] + " → " + proposed.value[key]));
const changed = computed(() => nextTeam.value
  ? JSON.stringify(nextTeam.value) !== JSON.stringify(room.value?.lineup) : changes.value.length > 0);
const reserves = computed(() => {
  const events = room.value?.events;
  if (changed.value || !events || events.some(e=>e.previous_profiles)) return [];
  return Object.values(events[0]?.recovery?.fallback ?? {});
});
const teamHosts = computed(() => {
  const names = nextTeam.value
    ? nextTeam.value.members.map(m => m.profile) : Object.values(proposed.value);
  return [...new Set([...names,...reserves.value].map(host))];
});
const proposal = ref<Awaited<ReturnType<typeof preview>>>();
const options = computed(() => changed.value ? proposal.value : room.value);
watch(() => room.value, (current) => {
  if (current && !current.active) {
    proposed.value = { ...current.profiles };
    nextTeam.value = current.lineup ? JSON.parse(JSON.stringify(current.lineup)) : undefined;
    if (!(asked.value in current.profiles)) asked.value = current.lineup?.reviewer ?? Object.keys(current.profiles)[0];
  }
  if (!current) follow.value = question.value = "";
});
watch([proposed, nextTeam, () => room.value?.version], async (_, __, cleanup) => {
  retryShare.value=false;
  followShare.value = false;
  proposal.value = undefined;
  if (!room.value || room.value.active || !changed.value) return;
  const controller = new AbortController();
  cleanup(() => controller.abort());
  try {
    const result = await preview(nextTeam.value ?? proposed.value, controller.signal);
    if (!controller.signal.aborted) proposal.value = result;
  } catch (cause) {
    if (!controller.signal.aborted) proposal.value = { issues: { team: cause instanceof Error ? cause.message : "Не удалось проверить состав." } };
  }
}, { deep: true });
const mayContinue = computed(() =>
  !!options.value?.consent?.team && (room.value?.rounds_left ?? 0) > 0 && teamHosts.value.every(Boolean));
const mayAsk = computed(() =>
  !!room.value?.consent?.[asked.value] && (room.value.questions_left ?? 0) > 0);
// Every sending needs its own consent, for the destinations the page shows right now.
watch([follow, followFiles, () => options.value?.consent?.team], () => { followShare.value = false; });
watch([question,questionFiles, () => room.value?.id, asked, () => room.value?.consent?.[asked.value]], () => {
  questionShare.value = false;
});

async function continueDiscussion() {
  const current = room.value;
  if (!current || !mayContinue.value || !followShare.value || !follow.value.trim()) return;
  const sent = await send("continue", {
    text: follow.value, attachments:attachments(followFiles.value), revision: app.config?.models_checksum, share: true,
    consent: options.value?.consent?.team,
    ...(changed.value ? { profiles: nextTeam.value ?? proposed.value } : {}),
  });
  if (sent) {follow.value = "";followFiles.value=[];}
}

async function askParticipant() {
  const current = room.value;
  const consent = current?.consent?.[asked.value];
  if (!consent || !question.value.trim()) return;
  const sent = await send("ask", { role: asked.value, text: question.value, attachments:attachments(questionFiles.value), share: true, consent });
  if (sent) {question.value = "";questionFiles.value=[];}
}
</script>

<template>
  <section class="team ui-page">
    <header class="team-head">
      <div>
        <p class="project">{{ project?.name }}</p>
        <h1 class="ui-page__title">Командная работа</h1>
      </div>
          <div v-if="!room && enabled" class="ui-tabs choose" role="group" aria-label="Способ обсуждения">
            <button type="button" :aria-pressed="mode === 'structured'" @click="mode = 'structured'">
              Независимый разбор
            </button>
            <button type="button" :aria-pressed="mode === 'dialogue'" @click="mode = 'dialogue'">
              Свободный диалог
            </button>
          </div>
      <button v-if="room && !room.active" class="ui-btn ui-btn--outlined" :disabled="loading" @click="open('')">
        <Plus :size="16" /> Новая задача
      </button>
      <button v-else-if="room" class="ui-btn ui-btn--danger ui-btn--outlined" :disabled="loading" @click="send('stop')">
        <Square :size="14" /> Остановить
      </button>
    </header>
    <p v-if="!enabled">Командная работа недоступна для этого проекта.</p>
    <template v-else>
      <div v-if="error || disconnected" class="notice" role="alert">
        {{ error || "Восстанавливаем связь с обсуждением…" }}
        <button class="ui-btn ui-btn--text" :disabled="loading" @click="open()"><RefreshCw :size="15" /> Обновить</button>
      </div>
      <label v-if="history.length" class="history">
        История
        <select class="ui-input" :value="room?.id ?? ''" :disabled="loading"
          @change="open(($event.target as HTMLSelectElement).value)">
          <option value="" disabled>Выберите обсуждение</option>
          <option v-for="item in history" :key="item.id" :value="item.id">
            {{ stages[item.status] }} · {{ item.goal }}
          </option>
        </select>
      </label>
      <p v-if="loading && !room" role="status">Загружаем обсуждение…</p>
      <template v-else>
        <section v-if="room" class="goal">
          <p class="state" role="status">
            <span v-if="room.active" class="pulse"></span>{{ stages[room.status] }}
            <small title="Учитываются только полученные ответы">
              {{ calls.length }}
              {{ plural(calls.length, "обращение", "обращения", "обращений") }} к моделям<span v-if="tokens != null">
                · {{ tokens }} {{ plural(tokens, "токен", "токена", "токенов") }}</span>
              <span v-if="cost"> · {{ cost }}</span>
            </small>
          </p>
          <h2>{{ room.goal.split("<attachment ")[0] }}</h2>
          <details v-if="room.goal.includes('<attachment ')"><summary>Вложения к задаче</summary><p>{{ room.goal.slice(room.goal.indexOf('<attachment ')) }}</p></details>
          <small v-if="autoTargets.length">Автоматические правки после проверки · {{ autoTargets.join(" · ") }}</small>
          <details v-if="room.project_context || room.directories?.length">
            <summary>Источники · {{ room.sources?.length ?? 0 }} начальных фрагментов</summary>
            <p v-if="room.project_context">{{ project?.name }} · {{ accessNames[room.access?.[0] ?? "read"] }}</p>
            <p v-for="(path,i) of room.directories" :key="path">@{{ i+1 }}/ · {{ path }} · {{ accessNames[room.access?.[i+1] ?? "read"] }}</p>
            <small>{{ room.sources?.join(" · ") || "Начальных фрагментов нет. Доступен поиск по подключённым папкам." }}</small>
          </details>
        </section>
        <TeamLineup v-if="!room && mode === 'dialogue'" :key="projectId" v-model="lineup"
          :project-id="projectId" :models="models" />
        <section v-else class="members" :class="{picking: !room}" aria-label="Участники">
          <div v-for="r in roles" :key="r.key" class="member" :class="r.key">
            <div class="who"><component v-if="room" :is="r.icon" :size="17" />{{ r.title }}</div>
            <b v-if="room">{{ room.profiles[r.key] }}</b>
            <select v-else v-model="picks[r.key]" :aria-label="r.title" class="ui-input">
              <option v-if="!picks[r.key]" value="" disabled>Выберите модель</option>
              <option v-for="m in models" :key="m.name" :value="m.name">{{ m.name }}{{ m.model !== m.name ? " · "+m.model : "" }}</option>
            </select>
            <small v-if="room">{{ roleStatus(r.key) }}</small>
          </div>
        </section>
        <form v-if="!room" class="compose task" @submit.prevent="start">
          <TeamInput :key="projectId" v-model="goal" v-model:files="files" :project-id="projectId"
                :members="members" label="Общая задача" placeholder="Что проверить в проекте? Какой результат нужен?" :rows="2" :limit="4000"
                @busy="preparing=$event" :project="project?.name" v-model:include="include" v-model:access="access"/>
          <details class="recovery">
            <summary>Время и восстановление</summary>
            <div class="settings-row">
              <label>Время обсуждения за раунд
                <select v-model="minutes" class="ui-input">
                  <option :value="null">{{ unlimited ? 'Без ограничения' : 'До 5 минут' }}</option>
                  <option v-for="n of (unlimited ? [1,5,15,30,60,120,240] : [1,3])" :key="n" :value="n">{{ n }} мин</option>
                </select>
              </label>
              <label>Повторы на той же модели
                <select v-model="retries" class="ui-input">
                  <option v-for="n of [0,1,2,3]" :key="n" :value="n">{{ n || 'Без повторов' }}</option>
                </select>
              </label>
            </div>
            <small>Действуют ограничения сервера. Автоповторы доступны бесплатным моделям.</small>
            <template v-if="unlimited">
              <label class="consent"><input v-model="useFallback" type="checkbox"/>Использовать резерв при временном сбое</label>
              <template v-if="useFallback">
                <label class="settings-row" v-for="m in members" :key="m.id">
                  <span>{{ m.title }} · {{ m.profile }}</span>
                  <select class="ui-input" :aria-label="'Резерв · '+m.title" :value="fallback[m.id] ?? ''"
                    @change="fallback[m.id]=($event.target as HTMLSelectElement).value">
                    <option value="">Без резерва</option>
                    <option v-for="alt in alternatives(m.id)" :key="alt.name" :value="alt.name">{{ alt.name }}</option>
                  </select>
                </label>
                <label v-if="fallbackHosts.length" class="consent">
                  <input v-model="allowFallback" type="checkbox"/>
                  Разрешаю передать материалы и историю роли выбранному резерву ({{ fallbackHosts.join(', ') }}).
                </label>
                <small v-else>Выберите резерв хотя бы для одного участника.</small>
              </template>
            </template>
          </details>
          <p v-if="!models.length || (mode === 'structured' && models.length < 2)" role="status">
            {{ mode === 'structured' ? 'Для независимой проверки нужны две модели.' : 'Добавьте модель для диалога.' }}
            <RouterLink to="/settings/models">Настроить модели</RouterLink>
          </p>
          <p v-else-if="mode === 'dialogue' && !valid" role="status">
            {{ selected.length && minimum > steps ? 'Нужно минимум ' + minimum + ' шагов. Доступно ' + steps + '.' : 'Выберите участников и модели.' }}
          </p>
          <p v-else-if="!valid" role="status">Выберите для критика отдельную модель.</p>
          <label v-else class="consent">
            <input v-model="share" type="checkbox" />
            <span>Разрешаю передать задачу, фрагменты кода, материалы и ответы участникам
              ({{ destinations.join(", ") }}).<template v-if="!unlimited"> До {{ steps }} шагов за раунд.</template></span>
          </label>
          <footer>
            <small>{{ minutes ? "До "+minutes+" мин за раунд" : unlimited ? "До готовности или остановки · бесплатный состав" : "Обсуждение можно остановить в любой момент." }}</small>
            <button class="ui-btn ui-btn--filled" :disabled="!fallbackReady || preparing || loading || !share || !valid || !goal.trim()">
              Начать обсуждение <ArrowRight :size="16" />
            </button>
          </footer>
        </form>
        <template v-else>
          <form v-if="['parallel', 'dialogue'].includes(room.status) && notes < 3" class="note" @submit.prevent="addNote">
            <select v-if="room.status === 'dialogue'" v-model="target" class="ui-input" aria-label="Адресат">
              <option value="all">Всем</option>
              <option v-for="r in roles" :key="r.key" :value="r.key">{{ r.title }} · {{ room.profiles[r.key] }}</option>
            </select>
            <TeamInput :key="room.id" v-model="note" v-model:files="noteFiles" :project-id="projectId"
              :members="members" :limit="800" :rows="2" placeholder="Что ещё учесть?"
              :label="room.status==='dialogue'?'Сообщение команде':'Уточнение для ведущего'"
              @busy="preparingNote=$event" @mention="id=>{if(room?.mode==='dialogue') target=id}"/>
            <button class="ui-btn ui-btn--tonal" :disabled="preparingNote || !note.trim() || loading" aria-label="Передать уточнение">
              <Send :size="17" />
            </button>
          </form>
          <article v-if="finalAnswer" class="answer">
            <h2 v-if="room.status === 'completed'"><CheckCheck :size="19" /> Итог после проверки</h2>
            <h2 v-else>Итог без проверки</h2>
            <MarkdownView class="team-markdown" :source="answerText" />
            <template v-for="patch in patches" :key="patch.index">
              <p v-if="patch.error" role="alert">{{ patch.error }}</p>
              <details v-else :open="!patch.result">
                <summary>{{ patch.path }} · {{ patch.result ? (patch.result.error || "Применено") : "Просмотр правки" }}</summary>
                <pre class="diff">{{ patch.diff }}</pre>
                <button v-if="patch.result?.copy" class="ui-btn ui-btn--tonal" @click="downloadCopy(patch.result.copy)">Скачать копию</button>
                <button v-else-if="!patch.result" class="ui-btn ui-btn--tonal" :disabled="loading || room.active"
                  @click="send('apply',{draft:finalAnswer.seq,index:patch.index,version:room.version})">Применить правку</button>
              </details>
            </template>
          </article>
          <article v-else-if="room.status === 'blocked'" class="blocked">
            <h2>Итог не подтверждён</h2>
            <MarkdownView v-if="room.events.at(-1)?.role !== 'system'" class="team-markdown" :source="room.events.at(-1)?.text" />
            <p v-else>{{ room.events.at(-1)?.text }}</p>
            <button class="ui-btn ui-btn--outlined" @click="clarify">
              Уточнить задачу
            </button>
          </article>
          <section class="feed" aria-label="Ход обсуждения" aria-live="polite">
            <h2><MessageCircle :size="17" /> Ход обсуждения</h2>
            <p v-if="!timeline.length" role="status">Ждём первые ответы…</p>
            <template v-for="item in rounds" :key="item.entry.seq">
              <h3 v-if="item.opened" class="round">Раунд {{ roundOf(item.entry) }}</h3>
              <article :class="item.entry.role">
                <div class="entry">
                  <strong>{{ label(item.entry) }}</strong>
                  <span v-if="item.entry.kind === 'ask'">{{ delivery(item.entry) }}</span>
                  <span v-if="item.entry.verdict">{{ verdicts[item.entry.verdict] }}</span>
                  <small v-if="item.entry.role !== 'system' && item.entry.role !== 'user'">
                    <template v-if="item.entry.title">{{ item.entry.title }} · {{ item.entry.role }} · </template>
                    {{ item.entry.profile ?? room.profiles[item.entry.role] }}
                    <span v-if="item.entry.elapsed_ms != null"> · {{ (item.entry.elapsed_ms / 1000).toFixed(1) }} с</span>
                  </small>
                  <small v-else-if="item.entry.role === 'user'">Вы</small>
                </div>
                <MarkdownView v-if="item.entry.role !== 'system'" class="team-markdown" :source="item.entry.text" />
                <p v-else>{{ item.entry.text }}</p>
                <small v-if="item.entry.sources">{{ item.entry.sources.join(" · ") || "Совпадений нет" }}</small>
              </article>
            </template>
          </section>
          <section v-if="room.can_retry && !changed && room.consent?.team" class="compose">
            <label class="consent"><input v-model="retryShare" type="checkbox"/>
              Разрешаю повторить шаг с теми же материалами и участниками ({{ teamHosts.join(", ") }}).
              <span v-if="reserves.length">С резервом {{ reserves.join(", ") }}.</span>
            </label>
            <button class="ui-btn ui-btn--tonal" :disabled="!retryShare || loading"
              @click="send('retry',{consent:room.consent.team,share:true})">Повторить шаг</button>
          </section>
          <section v-if="!room.active && room.consent" class="compose follow" aria-label="Продолжить обсуждение">
            <h2><RefreshCw :size="17" /> Продолжить обсуждение</h2>
            <details v-if="room.rounds_left">
              <summary>Изменить состав</summary>
              <TeamLineup v-if="nextTeam" v-model="nextTeam" :key="room.id" :project-id="projectId"
                :titles="room.titles" :models="models" />
              <button v-else-if="room.mode === 'dialogue'" class="ui-btn ui-btn--outlined"
                @click="nextTeam = classic(proposed)">Настроить роли</button>
              <div v-if="!nextTeam" class="members">
                <label v-for="r in roles" :key="r.key" class="member" :class="r.key">
                  <span class="who">{{ r.title }}</span>
                  <select v-model="proposed[r.key]" class="ui-input" :disabled="loading">
                    <option v-if="!host(proposed[r.key])" :value="proposed[r.key]" disabled>
                      {{ proposed[r.key] }} · недоступен
                    </option>
                    <option v-for="m in models" :key="m.name" :value="m.name">{{ m.name }}{{ m.model !== m.name ? " · "+m.model : "" }}</option>
                  </select>
                </label>
              </div>
            </details>
            <p v-if="changed">{{ nextTeam ? 'Изменён состав следующего раунда. Проверьте участников перед отправкой.' : changes.join(" · ") }}</p>
            <p v-if="!mayContinue" class="notice" role="status">
              {{ !room.rounds_left ? "Достигнут предел раундов. Начните новую задачу."
                : options?.issues?.team || (options ? "Обновите список моделей." : "Проверяем состав…") }}
            </p>
            <template v-else>
              <TeamInput :key="room.id" v-model="follow" v-model:files="followFiles" :project-id="projectId"
                :members="roster(proposed,nextTeam)" label="Что изменить, добавить или учесть дальше?" placeholder="Например, проверьте связанные тесты" :rows="3" :limit="4000"
                @busy="preparingFollow=$event" />
              <label class="consent">
                <input v-model="followShare" type="checkbox" />
                <span>Разрешаю передать задачу, уточнения и ответы между выбранными профилями, включая материалы
                  ({{ teamHosts.join(", ") }}).<template v-if="reserves.length"> С резервом {{ reserves.join(", ") }}.</template><template v-if="!options?.unlimited"> До {{ options?.steps ?? (room.mode === "dialogue" ? 12 : 6) }} шагов за раунд.</template></span>
              </label>
              <footer>
                <small>Осталось раундов: {{ room.rounds_left }}. Прежние ответы и уточнения остаются в истории.</small>
                <button class="ui-btn ui-btn--filled" :disabled="preparingFollow || loading || !followShare || !follow.trim()"
                  @click="continueDiscussion">
                  Продолжить <ArrowRight :size="16" />
                </button>
              </footer>
            </template>
          </section>
          <section v-if="!room.active && room.consent" class="compose ask" aria-label="Задать вопрос участнику">
            <h2><MessageCircle :size="17" /> Задать вопрос одному участнику</h2>
            <fieldset class="targets">
              <legend>Кому</legend>
              <label v-for="r in roles" :key="r.key">
                <input v-model="asked" type="radio" :value="r.key" />{{ r.title }}
              </label>
            </fieldset>
            <p v-if="!mayAsk" class="notice" role="status">
              {{ room.issues?.[asked] || "Достигнут предел вопросов. Начните новую задачу." }}
            </p>
            <template v-else>
              <TeamInput :key="room.id" v-model="question" v-model:files="questionFiles" :project-id="projectId"
                :members="members" label="Вопрос" placeholder="Что уточнить у участника?" :rows="2" :limit="2000"
                @busy="preparingQuestion=$event" @mention="asked=$event"/>
              <label class="consent">
                <input v-model="questionShare" type="checkbox" />
                <span>Разрешаю передать вопрос и материалы только профилю «{{ room.profiles[asked] }}»
                  ({{ host(room.profiles[asked]) }}). Одно обращение.</span>
              </label>
              <footer>
                <small>Отвечает только выбранный участник. Остальным ответ не пересылается.</small>
                <button class="ui-btn ui-btn--tonal" :disabled="preparingQuestion || loading || !questionShare || !question.trim()"
                  @click="askParticipant">
                  Спросить
                </button>
              </footer>
            </template>
          </section>
        </template>
        <small>История доступна до выхода из текущей сессии браузера.</small>
      </template>
    </template>
  </section>
</template>

<style scoped>
.recovery {border-top:1px solid var(--border);padding-top:13px;font-size:14px}
.recovery .consent {margin-top:12px}
.settings-row {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:center;margin:12px 0}
.settings-row label {display:grid;gap:5px}
@container(max-width:540px){.settings-row {grid-template-columns:minmax(0,1fr);gap:6px}}
.choose { gap: 4px; padding: 4px; }
.choose button { color: var(--accent); min-height: 37px; font-size: 14px; font-weight: 600; }
.team-head h1 { font-size: 25px; letter-spacing: -.5px; }
.team-head .project { font-size: 13px; margin-bottom: 3px; }
.team .picking .member { gap: 5px; padding: 12px 16px; }
.team .picking select { padding: 0 22px 0 0; min-height: 25px; background-color: transparent; border: none; background-position: right center; font-size: 15px; }
.team .task { padding: 16px 20px; gap: 14px; }
.task .consent { border-top: 1px solid var(--border); padding-top: 15px; }
.task footer button { font-weight: 600; padding-inline: 16px; }
@container (max-width: 450px) {
  .team .task { padding: 12px; }
  .choose { width:100%; border-radius: 16px; flex-wrap: nowrap; }
  .choose button { flex: 1; font-size: 12px; justify-content:center; padding: 4px 6px; border-radius: 13px; }
}
.choose [aria-pressed="true"] { background: var(--accent); color: var(--accent-contrast); }
.note select { flex: 0 1 210px; }
.team {
  --role-color: var(--info);
  display: flex;
  flex-direction: column;
  gap: 14px;
  max-width: 950px;
  padding-top: 24px;
  overflow-wrap: anywhere;
  container-type: inline-size;
}
.team > * { flex: none; }
.diff { max-height:360px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; font-size:13px; }
.team-head, .project, footer, .entry, h2, .history, .state, .who, .note {
  display: flex;
  gap: 8px;
  align-items: center;
}
.team-head, footer, .entry, .state { flex-wrap: wrap; }
.team-head, footer, .state { justify-content: space-between; gap: 12px; }
.project, .state { font-weight: 600; color: var(--accent); font-size: 14px; }
h2 { font-size: 17px; }
small, .history { font-size: 13px; color: var(--text-muted); font-weight: 400; }
.members { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.member, .compose, .answer, .feed article {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 16px;
}
.member, .compose, .goal, .feed, .answer { display: grid; gap: 10px; }
.member { padding: 13px; min-width: 0; grid-template-columns: minmax(0, 1fr); }
.who { color: var(--role-color); font-size: 14px; font-weight: 600; }
.analyst { --role-color: var(--info); }
.critic { --role-color: var(--warning); }
.lead { --role-color: var(--accent); }
.user { --role-color: var(--text-muted); }
.system { --role-color: var(--danger); }
.compose { gap: 16px; }
summary { cursor: pointer; color: var(--accent); font-weight: 600; }
details .members { margin-top: 10px; }
.consent { display: flex; align-items: flex-start; gap: 9px; font-size: 14px; cursor: pointer; }
.consent input { width: 18px; height: 18px; flex: none; accent-color: var(--accent); }
.team :is(.ui-btn, .ui-input) { min-height: 40px; }
.team .ui-input { min-width: 0; }
.notice { color: var(--danger); }
.answer { border-color: var(--accent); }
.blocked { display: grid; justify-items: start; gap: 10px; }
.blocked h2 { color: var(--warning); }
.answer h2 { color: var(--accent); }
.feed article { border-left: 3px solid var(--role-color); }
.feed article > p, .answer > p, .blocked > p { white-space: pre-wrap; }
.feed article > p, .feed article > .team-markdown { margin-top: 6px; }
.team-markdown { min-width: 0; max-width: 100%; overflow-x: auto; }
.entry strong { color: var(--role-color); }
.entry small { margin-left: auto; }
.entry span { font-size: 13px; color: var(--text-muted); }
.state small { margin-left: auto; }
.history { white-space: nowrap; }
.history select { flex: 1; text-overflow: ellipsis; }
.round { font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--text-muted); }
.targets { display: flex; flex-wrap: wrap; gap: 6px 18px; border: 0; padding: 0; margin: 0; }
.targets legend { font-size: 14px; font-weight: 600; margin-bottom: 4px; padding: 0; }
.targets label { display: flex; align-items: center; gap: 7px; font-size: 14px; cursor: pointer; }
.targets input { width: 18px; height: 18px; accent-color: var(--accent); }
.pulse { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
@container (max-width: 580px) {
  .note { flex-wrap: wrap; }
  .note select { flex-basis: 100%; }
  .note input { flex: 1; }
  .members { grid-template-columns: minmax(0, 1fr); gap: 6px; }
  .member { grid-template-columns: minmax(100px, auto) minmax(0, 1fr); align-items: center; padding: 10px; gap: 5px 10px; }
  .member small { grid-column: 1 / -1; }
  footer .ui-btn { width: 100%; }
}
</style>
