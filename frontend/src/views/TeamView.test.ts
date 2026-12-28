import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { enableAutoUnmount, flushPromises, mount } from "@vue/test-utils";
import { createPinia, setActivePinia } from "pinia";
import TeamView from "./TeamView.vue";
import { request } from "../api/client";
import { useAppStore } from "../stores/app";
import type { Entry, Room } from "../composables/useTeam";

vi.mock("../api/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("../api/client")>(),
  request: vi.fn(),
}));

enableAutoUnmount(afterEach);
beforeEach(() => {
  setActivePinia(createPinia());
  const app = useAppStore();
  app.projects = [{ id: "p1", name: "Project", root_path: "/tmp/p1" }];
  app.config = {
    llm_configured: true, llm_model: "m", llm_destination: "dst", default_llm_profile: "default",
    llm_profiles: [{ name: "default", model: "m", destination: "dst", configured: true }],
    knowledge_base_enabled: false, network_tools_enabled: false, network_allowlist: [],
    api_auth_enabled: true, execution_mode: "embedded", team_enabled: true,
  };
  vi.mocked(request).mockReset();
});

function entry(seq: number, kind: string, role: string, text: string, extra: Partial<Entry> = {}): Entry {
  return { seq, at: "", kind, role, text, ...extra };
}

async function openRoom(mode: Room["mode"], status: Room["status"], events: Entry[], extra: Partial<Room> = {}) {
  const room: Room = {
    id: "room", goal: "Задача", version: 5, status, active: false, mode, round: 1,
    profiles: { analyst: "a", critic: "b", lead: "c" }, events, ...extra,
  };
  vi.mocked(request).mockImplementation(async (url) => {
    if (url === "/api/projects/p1/team") return [room] as never;
    if (url === "/api/projects/p1/team/room") return room as never;
    throw new Error("Unexpected request: " + url);
  });
  const wrapper = mount(TeamView, {
    props: { projectId: "p1" },
    global: { stubs: { TeamInput: true, TeamLineup: true, RouterLink: true } },
  });
  await flushPromises();
  return wrapper;
}

describe("Markdown in team conversations", () => {
  it.each(["structured", "dialogue"] as const)("renders the feed and checked answer in %s mode", async (mode) => {
    const participantText = "### Довод\n\n**Важно**\n\n- Проверка\n\n[Источник](https://example.com)";
    const finalText = "**Вывод**\n\n| Показатель | Значение |\n| --- | --- |\n| Сумма | 42 |\n\n```text\nresult\n```";
    const wrapper = await openRoom(mode, "completed", [
      entry(1, mode === "structured" ? "analysis" : "share", "analyst", participantText),
      entry(2, "draft", "lead", finalText),
      entry(3, "review", "critic", "Принято", { verdict: "accept", responds_to: [2] }),
    ]);
    const feed = wrapper.get(".feed");
    expect(feed.get(".markdown-body").text()).toContain("Довод");
    expect(feed.get(".markdown-body").text()).not.toContain("###");
    expect(feed.get(".markdown-body strong").text()).toBe("Важно");
    expect(feed.get(".markdown-body li").text()).toBe("Проверка");
    expect(feed.get(".markdown-body a").attributes("href")).toBe("https://example.com");
    const answer = wrapper.get(".answer");
    expect(answer.get(".markdown-body strong").text()).toBe("Вывод");
    expect(answer.get(".markdown-body").text()).toContain("Сумма");
    expect(answer.get("pre code").text()).toContain("result");
    expect(answer.find(".copy-btn").exists()).toBe(true);
    expect(feed.text()).not.toContain("Вывод");
  });

  it("renders an unchecked answer while keeping structured patch controls", async () => {
    const wrapper = await openRoom("dialogue", "unverified", [
      entry(1, "draft", "m1", "**Готово**\n\n```team-edit\nsecret edit payload\n```", {
        patches: [{ path: "src/example.py", diff: "+ line", access: "review" }],
      }),
    ], { lineup: { members: [{ id: "m1", role: "lead", version: 1, profile: "c" }], writer: "m1", reviewer: null } });
    const answer = wrapper.get(".answer");
    expect(answer.get(".markdown-body strong").text()).toBe("Готово");
    expect(answer.text()).not.toContain("secret edit payload");
    expect(answer.get("pre.diff").text()).toBe("+ line");
    expect(answer.findAll("button").map(button => button.text())).toContain("Применить правку");
  });

  it("sanitizes model HTML and preserves literal system diagnostics", async () => {
    const wrapper = await openRoom("dialogue", "discussed", [
      entry(1, "share", "analyst", '**Ответ**\n\n<img src="x" onerror="alert(1)">\n\n[bad](javascript:alert(1))'),
      entry(2, "error", "system", "**diagnostic**"),
    ]);
    const body = wrapper.get(".feed .markdown-body");
    expect(body.get("strong").text()).toBe("Ответ");
    expect(body.find("img").exists()).toBe(false);
    expect(body.find("script").exists()).toBe(false);
    expect(body.find('a[href^="javascript:"]').exists()).toBe(false);
    expect(wrapper.get(".feed article.system p").text()).toBe("**diagnostic**");
  });
});
