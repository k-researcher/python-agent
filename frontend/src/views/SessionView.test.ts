import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { mount, flushPromises } from "@vue/test-utils";
import { createPinia, setActivePinia } from "pinia";
import { createRouter, createMemoryHistory } from "vue-router";
import SessionView from "./SessionView.vue";
import { useSessionStore } from "../stores/session";
import { useAppStore } from "../stores/app";
import type { Message } from "../api/types";

function createStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (key: string) => (store.has(key) ? (store.get(key) as string) : null),
    key: (index: number) => Array.from(store.keys())[index] ?? null,
    removeItem: (key: string) => void store.delete(key),
    setItem: (key: string, value: string) => void store.set(key, String(value)),
  };
}

let storage: Storage | null = null;

const router = createRouter({
  history: createMemoryHistory(),
  routes: [{ path: "/s/:id", component: SessionView, props: true }],
});

function apiMessage(id: number, overrides: Partial<Message> = {}): Message {
  return {
    id,
    session_id: "s1",
    role: "user",
    content: "привет",
    tool_call_id: null,
    tool_calls: null,
    token_count: null,
    skipped: false,
    kind: "normal",
    reasoning_content: null,
    reasoning_effort: null,
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

function prepareSession(id = "s1"): ReturnType<typeof useSessionStore> {
  useAppStore().config = {
    llm_configured: true, llm_model: "m", llm_destination: "dst", default_llm_profile: "default",
    llm_profiles: [{ name: "default", model: "m", destination: "dst", configured: true }],
    knowledge_base_enabled: false, network_tools_enabled: false, network_allowlist: [], api_auth_enabled: true,
    execution_mode: "embedded",
  };
  const session = useSessionStore();
  session.sessionId = id;
  session.session = {
    id,
    project_id: "p1",
    parent_id: null,
    mode: "dev",
    llm_profile: "default",
    title: "Тестовая сессия",
    status: "completed",
    error: null,
    archived: false,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
  session.messages = [
    apiMessage(1),
    apiMessage(2, { role: "assistant", kind: "assistant", content: "готово" }),
  ];
  return session;
}

beforeEach(() => {
  storage = createStorage();
  Object.defineProperty(window, "localStorage", { value: storage, configurable: true });
  setActivePinia(createPinia());
});

afterEach(() => {
  Object.defineProperty(window, "localStorage", { value: undefined, configurable: true });
  storage = null;
  vi.restoreAllMocks();
});

describe("SessionView", () => {
  it("keeps history readable but blocks sending to an unavailable model", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles = [];
    const send = vi.spyOn(store, "send");
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    expect(wrapper.text()).toContain("готово");
    expect(wrapper.get('[data-testid="session-model-unavailable"]').text()).toContain("История сохранена");
    expect(wrapper.get('[data-testid="composer-send"]').attributes("disabled")).toBeDefined();
    wrapper.findComponent({ name: "Composer" }).vm.$emit("send", { text: "draft", effort: "auto", files: [] });
    await flushPromises();
    expect(send).not.toHaveBeenCalled();
  });
  it("moves an idle session to another model from the composer", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles.push({ name: "other", model: "m2", destination: "dst", configured: true });
    const setModel = vi.spyOn(store, "setModel").mockResolvedValue();
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const select = wrapper.get('[data-testid="session-model-select"]');
    expect((select.element as HTMLSelectElement).value).toBe("default");
    await select.setValue("other");
    await flushPromises();
    expect(setModel).toHaveBeenCalledWith("other");
  });

  it("saves both preferences while streaming without sending another message", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles[0]!.reasoning_efforts = ["low", "high"];
    store.session!.configuration = { reasoning_effort: "high" };
    store.session!.status = "running";
    const send = vi.spyOn(store, "send");
    const patch = vi.spyOn(store, "setPreferences").mockImplementation(async value => {
      store.session!.configuration = { ...store.session!.configuration,
        ...(value.mode ? { pending_mode: value.mode } : value) };
    });
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const mode = wrapper.get('[data-testid="session-mode-select"]');
    const effort = wrapper.get('[data-testid="composer-effort"]');
    expect((effort.element as HTMLSelectElement).value).toBe("high");
    expect(mode.attributes("disabled")).toBeUndefined();
    expect(effort.attributes("disabled")).toBeUndefined();
    await mode.setValue("arch");
    await flushPromises();
    await effort.setValue("low");
    await flushPromises();
    expect(patch.mock.calls).toEqual([[{mode: "arch"}], [{reasoning_effort: "low"}]]);
    expect(store.session!.mode).toBe("dev");
    expect(store.session!.configuration!.reasoning_effort).toBe("low");
    expect(send).not.toHaveBeenCalled();
    expect((mode.element as HTMLSelectElement).value).toBe("arch");
    expect((effort.element as HTMLSelectElement).value).toBe("low");
    expect(wrapper.get('[data-testid="agent-settings-button"]').text()).toContain("Архитектор");
    await effort.setValue("auto");
    await flushPromises();
    expect(patch).toHaveBeenLastCalledWith({ reasoning_effort: "auto" });
    wrapper.unmount();
  });

  it("rolls back rejected changes without losing a draft", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles[0]!.reasoning_efforts = ["low", "high"];
    vi.spyOn(store, "setPreferences").mockRejectedValue(new Error("Нет доступа"));
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    await wrapper.get('[data-testid="composer-input"]').setValue("Черновик");
    const mode = wrapper.get('[data-testid="session-mode-select"]');
    const effort = wrapper.get('[data-testid="composer-effort"]');
    await mode.setValue("arch");
    await flushPromises();
    await effort.setValue("high");
    await flushPromises();
    expect((mode.element as HTMLSelectElement).value).toBe("dev");
    expect((effort.element as HTMLSelectElement).value).toBe("auto");
    expect(wrapper.get('[data-testid="session-model-error"]').text()).toContain("Нет доступа");
    expect((wrapper.get('[data-testid="composer-input"]').element as HTMLTextAreaElement).value).toBe("Черновик");
    wrapper.unmount();
  });

  it("explains a fixed reasoning level and keeps the child role locked", async () => {
    const store = prepareSession();
    store.session!.parent_id = "parent";
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    expect(wrapper.find('[data-testid="session-mode-select"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="composer-effort"]').attributes("disabled")).toBeDefined();
    expect(wrapper.text()).toContain("нет ручного выбора");
    wrapper.unmount();
  });

  it("keeps the model while a run is active", async () => {
    const store = prepareSession();
    store.session = { ...store.session!, status: "running" };
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    expect(wrapper.get('[data-testid="session-model-select"]').attributes("disabled")).toBeDefined();
  });

  it("offers a working model when the session model is gone", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles = [{ name: "other", model: "m2", destination: "dst", configured: true }];
    const setModel = vi.spyOn(store, "setModel").mockResolvedValue();
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    expect(wrapper.get('[data-testid="session-model-unavailable"]').text()).toContain("Выберите другую модель");
    const select = wrapper.get('[data-testid="session-model-select"]');
    expect(select.attributes("disabled")).toBeUndefined();
    const gone = select.findAll("option").find(option => option.attributes("value") === "default");
    expect(gone?.text()).toContain("недоступна");
    expect(gone?.attributes("disabled")).toBeDefined();
    await select.setValue("other");
    await flushPromises();
    expect(setModel).toHaveBeenCalledWith("other");
  });

  it("restores the select and shows the reason when the change is refused", async () => {
    const store = prepareSession();
    useAppStore().config!.llm_profiles.push({ name: "other", model: "m2", destination: "dst", configured: true });
    vi.spyOn(store, "setModel").mockRejectedValue(new Error("Остановите сессию, чтобы сменить модель."));
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const select = wrapper.get('[data-testid="session-model-select"]');
    await select.setValue("other");
    await flushPromises();
    expect((select.element as HTMLSelectElement).value).toBe("default");
    expect(wrapper.get('[data-testid="session-model-error"]').text()).toContain("Остановите сессию");
  });

  it("explains why a run stopped by itself and links to the model settings", async () => {
    const store = prepareSession();
    store.session = { ...store.session!, status: "stopped", error_code: "cost_unknown" };
    const push = vi.spyOn(router, "push").mockResolvedValue(undefined);
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const notice = wrapper.get('[data-testid="session-stop-reason"]');
    expect(notice.text()).toContain("у модели не указана цена");
    await notice.get("button").trigger("click");
    expect(push).toHaveBeenCalledWith({ name: "settings-models" });

    store.session = { ...store.session!, status: "running" };
    await flushPromises();
    expect(wrapper.find('[data-testid="session-stop-reason"]').exists()).toBe(false);

    store.session = { ...store.session!, status: "stopped", error_code: "user_requested" };
    await flushPromises();
    expect(wrapper.find('[data-testid="session-stop-reason"]').exists()).toBe(false);
    wrapper.unmount();
  });
  it("shows child approvals in the parent conversation and opens the child", async () => {
    const store = prepareSession();
    store.children = [{ ...store.session!, id: "child", parent_id: "s1",
      title: "Первый пост", status: "awaiting_confirmation" }];
    const push = vi.spyOn(router, "push").mockResolvedValue(undefined);
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const banner = wrapper.get('[data-testid="child-waiting"]');
    expect(banner.text()).toContain("ждут вашего подтверждения");
    await banner.get("button").trigger("click");
    expect(push).toHaveBeenCalledWith("/s/child");
    store.children = [];
    await flushPromises();
    expect(wrapper.find('[data-testid="child-waiting"]').exists()).toBe(false);
    wrapper.unmount();
  });

  it("lets a child return to its parent session", async () => {
    const store = prepareSession();
    store.session!.parent_id = "parent";
    const push = vi.spyOn(router, "push").mockResolvedValue(undefined);
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    await wrapper.get('[data-testid="parent-session"]').trigger("click");
    expect(push).toHaveBeenCalledWith("/s/parent");
    wrapper.unmount();
  });
  it("retains a long session title in its tooltip", async () => {
    const store = prepareSession();
    const title = "Очень длинный заголовок сессии ".repeat(30);
    store.session!.title = title;
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    expect(wrapper.get('[data-testid="session-title"]').text()).toBe(title.trim());
    expect(wrapper.get('[data-testid="session-title"]').attributes("title")).toBe(title);
  });

  it("shows a localized status while retaining the server status in data", async () => {
    prepareSession();
    const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
    await flushPromises();
    const status = wrapper.get('[data-testid="session-status"]');
    expect(status.text()).toBe("Завершена");
    expect(status.attributes("data-status")).toBe("completed");
  });

  it("renders the session title and timeline messages", async () => {
    prepareSession();
    useAppStore().config = null;
    const wrapper = mount(SessionView, {
      props: { id: "s1" },
      global: { plugins: [router] },
    });
    await flushPromises();

    expect(wrapper.get('[data-testid="session-title"]').text()).toBe("Тестовая сессия");
    expect(wrapper.find('[data-testid="chat-timeline"]').exists()).toBe(true);
  });

  it("opens the session in the store on mount", async () => {
    const sessionStore = useSessionStore();
    sessionStore.sessionId = null;
    sessionStore.session = null;
    const openSpy = vi
      .spyOn(sessionStore, "open")
      .mockResolvedValue(undefined);

    const wrapper = mount(SessionView, {
      props: { id: "stale" },
      global: { plugins: [router] },
    });
    await flushPromises();
    expect(openSpy).toHaveBeenCalledWith("stale");
    wrapper.unmount();
  });

  it("sends a message through the store and keeps the draft per session", async () => {
    prepareSession();
    const sendSpy = vi.spyOn(useSessionStore(), "send").mockResolvedValue(undefined);
    const wrapper = mount(SessionView, {
      props: { id: "s1" },
      global: { plugins: [router] },
    });
    await flushPromises();

    await wrapper.get('[data-testid="composer-input"]').setValue("продолжим");
    await wrapper.get('[data-testid="composer-input"]').trigger("keydown", { key: "Enter" });
    await flushPromises();

    expect(sendSpy).toHaveBeenCalledWith("продолжим", undefined, []);
  });

  it("calls stop when the Composer emits stop", async () => {
    prepareSession();
    const stopSpy = vi.spyOn(useSessionStore(), "stop").mockResolvedValue(undefined);
    const wrapper = mount(SessionView, {
      props: { id: "s1" },
      global: { plugins: [router] },
    });
    await flushPromises();
    // Force busy state to show the Stop button.
    const store = useSessionStore();
    if (store.session) store.session = { ...store.session, status: "running" };
    await flushPromises();

    const stopBtn = wrapper.find('[data-testid="composer-stop"]');
    expect(stopBtn.exists()).toBe(true);
    await stopBtn.trigger("click");
    expect(stopSpy).toHaveBeenCalled();
  });

  it("shows an empty state when there are no messages", async () => {
    const store = prepareSession();
    store.messages = [];
    const wrapper = mount(SessionView, {
      props: { id: "s1" },
      global: { plugins: [router] },
    });
    await flushPromises();
    expect(wrapper.get('[data-testid="session-empty"]').text()).toContain("Сообщений пока нет");
  });

  it("shows openError for a failed open of B instead of stale data from A", async () => {
    prepareSession("s1"); // store is loaded with session A
    const sessionStore = useSessionStore();
    const openSpy = vi
      .spyOn(sessionStore, "open")
      .mockRejectedValue(new Error("cannot open B"));
    const wrapper = mount(SessionView, {
      props: { id: "s2" },
      global: { plugins: [router] },
    });
    await flushPromises();

    expect(openSpy).toHaveBeenCalledWith("s2");
    // A's content must not leak into the B route.
    expect(wrapper.find('[data-testid="session-title"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="open-error"]').text()).toContain("cannot open B");
  });

  it("retries opening B after an error and then renders B", async () => {
    const sessionStore = useSessionStore();
    prepareSession("s1"); // A is loaded
    const openSpy = vi
      .spyOn(sessionStore, "open")
      .mockRejectedValueOnce(new Error("first attempt failed"))
      .mockImplementation(async (id: string) => {
        sessionStore.sessionId = id;
        sessionStore.session = {
          id,
          project_id: "p1",
          parent_id: null,
          mode: "dev",
          llm_profile: "default",
          title: "Сессия B",
          status: "completed",
          error: null,
          archived: false,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        };
        sessionStore.messages = [];
      });

    const wrapper = mount(SessionView, {
      props: { id: "s2" },
      global: { plugins: [router] },
    });
    await flushPromises();
    expect(wrapper.get('[data-testid="open-error"]').text()).toContain("first attempt failed");

    await wrapper.get('[data-testid="open-retry"]').trigger("click");
    await flushPromises();

    expect(wrapper.get('[data-testid="session-title"]').text()).toBe("Сессия B");
    expect(wrapper.find('[data-testid="open-error"]').exists()).toBe(false);
    expect(openSpy).toHaveBeenCalledTimes(2);
  });

  it("restores the draft when sending a message fails", async () => {
    prepareSession();
    const sendSpy = vi
      .spyOn(useSessionStore(), "send")
      .mockRejectedValue(new Error("send failed"));
    const wrapper = mount(SessionView, {
      props: { id: "s1" },
      global: { plugins: [router] },
    });
    await flushPromises();

    await wrapper.get('[data-testid="composer-input"]').setValue("не потерять текст");
    await wrapper.get('[data-testid="composer-input"]').trigger("keydown", { key: "Enter" });
    await flushPromises();

    expect(sendSpy).toHaveBeenCalledWith("не потерять текст", undefined, []);
    expect(wrapper.get('[data-testid="send-error"]').text()).toContain("send failed");
    // The lost text is restored into the composer.
    expect(
      (wrapper.get('[data-testid="composer-input"]').element as HTMLTextAreaElement).value,
    ).toBe("не потерять текст");
  });
});

it("shows engine usage and unavailable health without history mutations or tuning", async () => {
  const store = prepareSession();
  Object.assign(store.session!, { llm_profile: null, engine_profile: "personal", engine_state: {
    health: { status: "unavailable", diagnostic: "engine недоступен" },
    usage: { input_tokens: 12, output_tokens: 3, cache_tokens: null, reported_cost: null, estimated_cost: true },
  } });
  const wrapper = mount(SessionView, { props: { id: "s1" }, global: { plugins: [router] } });
  await flushPromises();
  expect(wrapper.get('[data-testid="engine-health"]').text()).toContain("недоступен");
  expect(wrapper.get('[data-testid="engine-usage"]').text()).toContain("12");
  expect(wrapper.get('[data-testid="engine-usage"]').text()).toContain("неизвестна");
  expect(wrapper.find('[data-testid="composer-effort"]').exists()).toBe(false);
  expect(wrapper.find('[data-testid="edit-message"]').exists()).toBe(false);
  expect(wrapper.find('[data-testid="regenerate"]').exists()).toBe(false);
  expect(wrapper.find('[data-testid="fork"]').exists()).toBe(false);
  expect(wrapper.find('[data-testid="switch-branch"]').exists()).toBe(false);
  wrapper.unmount();
});
