<script setup lang="ts">
import { computed, ref, watch } from "vue";
import type { ReasoningOptions } from "../../api/modelSettings";
import { reasoningLabel } from "../chat/reasoning";

const props = defineProps<{ value?: ReasoningOptions; busy: boolean }>();
const emit = defineEmits<{ save: [value: ReasoningOptions] }>();
const levels = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const parameter = ref<ReasoningOptions["wire_parameter"]>(null);
const selected = ref<string[]>([]);
const preferred = ref("");
const binary = computed(() => parameter.value === "enable_thinking");

function restore() {
  const source = props.value;
  parameter.value = source?.supported ? source.wire_parameter : null;
  selected.value = [...(source?.allowed_efforts ?? [])];
  preferred.value = source?.default_effort ?? "";
}

watch(() => JSON.stringify(props.value), restore, { immediate: true });
const allowed = computed(() => {
  if (!parameter.value) return [];
  if (binary.value) return ["none", "high"];
  return levels.filter(level => selected.value.includes(level));
});
watch(allowed, values => {
  if (!values.includes(preferred.value)) preferred.value = "";
});
const patch = computed<ReasoningOptions>(() => ({
  ...props.value,
  supported: !!parameter.value,
  wire_parameter: parameter.value,
  allowed_efforts: allowed.value,
  default_effort: allowed.value.includes(preferred.value) ? preferred.value : null,
}));
const summary = computed(() => {
  if (!props.value?.supported || !props.value.wire_parameter) return "Без ручного выбора";
  if (props.value.wire_parameter === "enable_thinking") return "Вкл. / выкл.";
  return props.value.allowed_efforts.map(reasoningLabel).join(", ");
});
</script>

<template>
  <details class="model-reasoning">
    <summary>Рассуждения · {{ summary }}</summary>
    <p class="ui-field__help">Для всех чатов профиля. Выбирайте только параметры и уровни, которые принимает сервер модели.</p>
    <fieldset :disabled="busy">
      <label class="ui-field">Параметр сервера
        <select class="ui-input" v-model="parameter" aria-label="Параметр рассуждений">
          <option :value="null">Без ручного выбора</option>
          <option value="reasoning_effort">Уровень · reasoning_effort</option>
          <option value="enable_thinking">Вкл. / выкл. · enable_thinking</option>
          <option value="thinking_budget">Лимит токенов · thinking_budget</option>
        </select>
      </label>
      <div v-if="parameter && !binary" class="levels">
        <label v-for="level in levels" :key="level">
          <input type="checkbox" v-model="selected" :value="level" /> {{ reasoningLabel(level) }}
        </label>
      </div>
      <label v-if="allowed.length" class="ui-field">По умолчанию
        <select class="ui-input" v-model="preferred" aria-label="Начальный уровень">
          <option value="">Выбирает сервер</option>
          <option v-for="level in allowed" :key="level" :value="level">
            {{ binary ? (level === "none" ? "Выкл." : "Вкл.") : reasoningLabel(level) }}
          </option>
        </select>
      </label>
      <div class="actions">
        <button type="button" class="ui-btn ui-btn--filled" :disabled="!!parameter && !allowed.length" @click="emit('save', patch)">Сохранить уровни</button>
        <button type="button" class="ui-btn" @click="restore">Отменить изменения</button>
      </div>
    </fieldset>
  </details>
</template>

<style scoped>
.model-reasoning { margin-top: 12px; font-size: 0.85rem; }
summary { cursor: pointer; color: var(--link); }
fieldset { display: grid; gap: 12px; border: 0; padding: 0; min-width: 0; margin: 0; }
.levels, .actions { display: flex; flex-wrap: wrap; gap: 8px 14px; }
.levels label { display: inline-flex; align-items: center; gap: 4px; }
</style>
