<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from "vue";
import { AtSign, Folder, Plus, Mic, Paperclip, Square, X } from "lucide-vue-next";
import { request } from "../api/client";
import { transcribe } from "../api/speech";
import { useVoiceInput, insertText } from "./chat/voice";
import type { Source, TeamMember } from "../composables/useTeam";

const props = defineProps<{
  projectId: string; label: string; placeholder: string; limit: number; rows: number;
  members: TeamMember[]; project?: string;
}>();
const emit = defineEmits<{ mention: [id:string]; busy: [value:boolean] }>();
const text = defineModel<string>({ required: true });
const files = defineModel<Source[]>("files", { required:true });
const include = defineModel<boolean>("include");
const access = defineModel<Source["access"]>("access");
const area = ref<HTMLTextAreaElement>();
const picker = ref<HTMLInputElement>();
const error = ref("");
const busy = ref(false);
const mode = ref<"directory"|"link"|null>(null);
const input = ref("");
const url = "/api/projects/" + encodeURIComponent(props.projectId) + "/team/";
const controller = new AbortController();
function put(value:string, start=area.value?.selectionStart ?? text.value.length) {
  const result = insertText(text.value,start,area.value?.selectionEnd ?? start,value);
  if (result.text.length > props.limit) {
    error.value = "Текст не помещается в поле. Сократите сообщение.";
    return false;
  }
  text.value=result.text;
  void nextTick(() => { area.value?.focus(); area.value?.setSelectionRange(result.caret,result.caret); });
  return true;
}
const voice = useVoiceInput({ transcribe:async audio => (await transcribe(audio)).text, onText:piece => put(piece) });
const { state, seconds, error: voiceError } = voice;
watch(() => busy.value || state.value !== "idle" || mode.value !== null, flag => emit("busy", flag));
onBeforeUnmount(() => { controller.abort(); emit("busy", false); });

const filter = ref<string|null>(null);
const mirror = ref<HTMLDivElement>();
function tagFor(m:TeamMember) {
  const duplicate = props.members.filter(item => item.profile === m.profile).length > 1;
  return "@" + m.profile + (duplicate ? "#" + m.id : "");
}
const fragments = computed(() => {
  const tags = props.members.map(tagFor).sort((a,b)=>b.length-a.length);
  const parts: {text:string; tagged:boolean}[] = [];
  let start = 0;
  for (const match of text.value.matchAll(/(?<!\S)@/gu)) {
    const i = match.index;
    if (i < start) continue;
    const tag = tags.find(t=>text.value.startsWith(t,i) && !/[\p{L}\p{N}_-]/u.test(text.value[i+t.length] ?? ""));
    if (!tag) continue;
    parts.push({text:text.value.slice(start,i),tagged:false},{text:tag,tagged:true});
    start = i + tag.length;
  }
  parts.push({text:text.value.slice(start)+"\n",tagged:false});
  return parts;
});
function syncScroll() {
  if (mirror.value && area.value) mirror.value.scrollTop=area.value.scrollTop;
}
watch(text,()=>nextTick(syncScroll));
const choices = computed(() => props.members.filter(m => {
  const query = filter.value?.toLowerCase() ?? "";
  return [m.profile,m.model,m.title,m.id].some(value => {
    const name = value.toLowerCase();
    return name.includes(query) || name.replace(/(\p{L})\p{L}+(?=\d)/gu, "$1").startsWith(query);
  });
}));
function lookup() {
  const el = area.value;
  filter.value = el ? el.value.slice(0,el.selectionStart).match(/(?:^|\s)@([^\s@]*)$/u)?.[1] ?? null : null;
}
function mention(m:TeamMember) {
  const tag = tagFor(m);
  if (put(tag,(area.value?.selectionStart ?? 0) - (filter.value?.length ?? 0) - 1)) emit("mention",m.id);
  filter.value = null;
}
async function post(source:string, data:object) {
  return request<Source>(url+source,{method:"POST",signal:controller.signal,body:JSON.stringify(data)});
}
async function add(source:"attachment"|"link"|"directory", data:object) {
  if (files.value.filter(f=>!!f.path === (source==="directory")).length>=10) throw new Error("Можно добавить до 10 папок и 10 вложений.");
  const entry=await post(source,data);
  if (controller.signal.aborted) return;
  if (entry.path && files.value.some(f=>f.path===entry.path)) throw new Error("Папка уже добавлена.");
  files.value=[...files.value,{...entry,link:source==="link",access:"read"}];
}
function report(cause:unknown) {
  error.value = cause instanceof Error ? cause.message : "Не удалось добавить материал.";
}
async function submit() {
  if (!mode.value || busy.value || !input.value.trim()) return;
  busy.value=true;
  error.value="";
  try {
    await add(mode.value,{value:input.value.trim()});
    mode.value=null;
    input.value="";
  } catch (cause) { report(cause); }
  finally { busy.value=false; }
}
async function upload() {
  const batch = Array.from(picker.value?.files ?? []);
  if (picker.value) picker.value.value="";
  busy.value=true;
  error.value="";
  try {
    for (const file of batch) {
      if (controller.signal.aborted) break;
      if (file.size>10*1024*1024) throw new Error(file.name+" превышает 10 МБ.");
      const data=await new Promise<string>((resolve,reject)=>{
        const reader=new FileReader();
        reader.onload=()=>resolve(String(reader.result).split(",")[1]);
        reader.onerror=()=>reject(new Error("Ошибка чтения "+file.name));
        reader.readAsDataURL(file);
      });
      await add("attachment",{name:file.name,data});
    }
  } catch (cause) { report(cause); }
  finally { busy.value=false; }
}
</script>
<template>
  <div class="editor">
    <b class="heading">{{ label }}</b>
    <div class="box">
      <div class="field">
      <div ref="mirror" aria-hidden="true" class="mirror"><span v-for="(part,n) in fragments" :key="n" :class="{tag:part.tagged}">{{ part.text }}</span></div>
      <textarea :aria-label="label" @scroll="syncScroll" ref="area" v-model="text" class="ui-input" :maxlength="limit" :rows="rows" :placeholder="placeholder"
        @input="lookup" @click="lookup" @keyup.left="lookup" @keyup.right="lookup" @keydown.esc="filter=null"
        @keydown.enter="e=>{if(filter!==null && choices.length){e.preventDefault();mention(choices[0]);}}" />
      </div>
    <div v-if="filter!==null" class="bar list">
      <button v-for="m in choices" :key="m.id" type="button" class="ui-btn ui-btn--tonal" @click="mention(m)">
        @{{ m.profile }} · {{ m.title }} <small v-if="m.model!==m.profile">{{ m.model }}</small>
      </button>
      <small v-if="!choices.length">Такого участника нет в составе</small>
      <button type="button" class="ui-btn" aria-label="Закрыть список" @click="filter=null"><X :size="15"/></button>
    </div>
    <div class="bar">
      <button type="button" class="ui-btn ui-btn--tonal" @click="state==='idle' ? voice.start() : state==='recording' ? voice.finish() : voice.cancel()">
        <Mic v-if="state==='idle'" :size="16"/><Square v-else :size="14"/>
        {{ state==="idle" ? "Диктовка" : state==="recording" ? "Остановить · "+seconds+" с" : "Отменить диктовку" }}
      </button>
      <button type="button" class="ui-btn ui-btn--tonal" @click="put('@') && (filter='')"><AtSign :size="16"/>Участник</button>
    </div>
    </div>
    <div v-if="project" class="bar project-line">
      <label class="scope"><input v-model="include" type="checkbox"/> <b>Проект</b> · {{ project }}</label>
      <select v-if="include" v-model="access" class="ui-input" aria-label="Доступ к проекту">
        <option value="read">Поиск и чтение</option><option value="review">Правки с проверкой</option><option value="auto">Автоматические правки</option>
      </select>
    </div>
    <div class="bar" :class="{materials:project}">
      <b v-if="project" class="scope heading">Дополнительные материалы</b>
      <input ref="picker" hidden multiple type="file" @change="upload"/>
      <button type="button" :disabled="busy" class="ui-btn ui-btn--tonal" @click="picker?.click()"><Paperclip :size="16"/>Файлы</button>
      <button v-if="project" type="button" :disabled="busy" class="ui-btn ui-btn--tonal" @click="mode='directory';input=''"><Folder :size="16"/>Папка по пути</button>
      <button type="button" :disabled="busy" class="ui-btn ui-btn--tonal" @click="mode='link';input=''"><Plus :size="16"/>Ссылка</button>
    </div>
    <div v-if="mode" class="bar">
      <input v-model="input" class="ui-input scope" :disabled="busy" :placeholder="mode==='link'?'https://…':'Абсолютный путь на компьютере агента'"
        :aria-label="mode==='link'?'Адрес страницы':'Путь к папке'" @keydown.enter.prevent="submit" />
      <button type="button" class="ui-btn ui-btn--tonal" :disabled="busy || !input.trim()" @click="submit">{{ mode==="link"?"Загрузить страницу":"Добавить папку" }}</button>
      <button type="button" class="ui-btn" :disabled="busy" aria-label="Отмена" @click="mode=null;error=''"><X :size="16"/></button>
    </div>
    <div v-for="(file,i) in files" :key="i" class="source">
      <small>{{ file.path ? "Папка" : file.link ? "Ссылка" : "Файл" }}</small>
      <code v-if="file.path">{{ file.path }}</code>
      <details v-else class="scope"><summary :title="file.kind" :class="{link:file.link}">{{ file.link ? file.text.split("\n")[0] : file.name }}<small v-if="file.kind!=='Текст' && file.kind!=='Страница'"> · {{ file.kind }}</small></summary><pre>{{ file.text }}</pre></details>
      <select v-if="project && file.kind!=='Только описание'" v-model="file.access" :aria-label="'Доступ · '+(file.path||file.name)" class="ui-input">
        <option value="read">{{ file.path ? "Поиск и чтение" : "Только чтение" }}</option><option value="review">{{ file.path?'Правки с проверкой':'Изменить копию с проверкой' }}</option>
        <option value="auto">{{ file.path?'Автоматические правки':'Автоправки копии' }}</option>
      </select>
      <button type="button" class="ui-btn" :aria-label="'Убрать '+(file.path||file.name)" @click="files=files.filter((_,n)=>n!==i)"><X :size="16"/></button>
    </div>
    <small v-if="busy" role="status">Подготовка материалов…</small>
    <small v-if="error || voiceError" role="alert">{{ error || voiceError }}</small>
  </div>
</template>
<style scoped>
.editor {display:grid;gap:10px;min-width:0;flex:1;grid-template-columns:minmax(0,1fr)}
.bar {display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.bar .ui-btn, small {font-size:13px}
.scope {flex:1 1 175px;min-width:0;font-size:14px}
select {width:auto;max-width:100%;font-size:14px}
summary {color:var(--accent);cursor:pointer}
pre {white-space:pre-wrap;max-height:190px;overflow:auto;font-size:12px}
small {color:var(--text-muted)}
.heading {font-size:16px}
.box {border:1px solid var(--border);border-radius:11px;padding:13px 14px 9px;min-width:0}
.box:focus-within {border-color:var(--accent)}
.field {position:relative;margin-bottom:10px}
.field textarea.ui-input,.mirror {display:block;box-sizing:border-box;width:100%;margin:0;border:none;padding:0;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:break-word;font:inherit;font-size:15px;line-height:1.45;letter-spacing:normal;tab-size:4;overflow-y:auto}
.field textarea.ui-input {color:transparent;caret-color:var(--text);position:relative;background:transparent;resize:vertical;outline:none;box-shadow:none;min-height:44px}
.field textarea::placeholder {color:var(--text-muted)}
.field textarea::selection {background:var(--accent);color:var(--accent-contrast)}
.mirror {position:absolute;inset:0;color:var(--text);pointer-events:none;scrollbar-width:none}
.tag {color:var(--accent);text-shadow:.4px 0 currentColor}
@media (forced-colors:active) { .mirror {display:none} .field textarea.ui-input {color:CanvasText} }
.editor .bar .ui-btn {min-height:33px;padding:6px 11px;gap:6px;font-weight:600}
.project-line {padding:4px 0}
.project-line input {width:17px;height:17px;accent-color:var(--accent);vertical-align:middle;margin:0 6px 0 0}
.materials {border-top:1px solid var(--border);padding:15px 0 5px}
.editor select.ui-input {background-color:var(--bg);border:0;min-height:31px;padding:4px 25px 4px 10px;color:var(--accent);font-size:13px}
.source {display:grid;grid-template-columns:minmax(60px,13%) minmax(0,1fr) minmax(140px,24%) 22px;align-items:center;gap:12px}
.source code {font-size:13px;color:var(--accent);padding:4px 6px;background:var(--bg-subtle);border-radius:5px}
.source select {width:100%}
.source .ui-btn {padding:0;min-height:26px;color:var(--accent);grid-column:-2}
.source summary {list-style:none;color:var(--text)}
.source summary.link {color:var(--accent)}
.source summary:hover {text-decoration:underline}
.source summary::-webkit-details-marker {display:none}
@container(max-width:580px) {
  .source {grid-template-columns:minmax(0,1fr) 26px;gap:5px}
  .source small,.source details,.source code,.source select {grid-column:1}
  .source .ui-btn {grid-row:1/3;grid-column:2}
  .materials .heading {flex-basis:100%}
  .box {padding:10px}
}
[role=alert] {color:var(--danger)}
.list {padding:8px;border:1px solid var(--border);border-radius:var(--radius-lg)}
</style>
