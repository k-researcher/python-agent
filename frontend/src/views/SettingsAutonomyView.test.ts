import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, expect, it, vi } from "vitest";
import { api, request } from "../api/client";
import SettingsAutonomyView from "./SettingsAutonomyView.vue";

vi.mock("../api/client", () => ({ api: { projects: vi.fn() }, request: vi.fn() }));
const enabled = { enabled: true, revision: "v1", commit: "deny", push: "deny", delete: "ask" };

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(api.projects).mockResolvedValue([{ id: "a", name: "Сфера", root_path: "/copy" }]);
});

async function show() {
  const wrapper = mount(SettingsAutonomyView, { global: { stubs: { SettingsHeader: true } } });
  await flushPromises();
  return wrapper;
}

it("requires a project and an explicit switch, offers all three choices for every rule", async () => {
  vi.mocked(request).mockResolvedValueOnce({ ...enabled, enabled: false }).mockResolvedValue(enabled);
  const wrapper = await show();
  expect(wrapper.text()).toContain("/copy");
  expect(wrapper.find(".rule").exists()).toBe(false);
  await wrapper.get('[role="switch"]').trigger("click");
  await flushPromises();
  expect(request).toHaveBeenLastCalledWith("/api/projects/a/autonomy", {
    method: "PUT", body: JSON.stringify(enabled),
  });
  const push = wrapper.get('select[aria-label="Отправка изменений в Git"]');
  const controls=wrapper.findAll("select[aria-label]").filter(s=>s.find('option[value="ask"]').exists());
  expect(controls).toHaveLength(15);
  for(const control of controls) {
    expect(control.findAll("option").map(o=>o.attributes("value"))).toEqual(["allow","ask","deny"]);
  }
  expect(push.text()).toContain("Разрешить");
  expect(push.text()).toContain("Запретить");
});

it("reverts to saved values on rejection", async () => {
  vi.mocked(request).mockResolvedValueOnce(enabled).mockRejectedValueOnce(new Error("Conflict"))
    .mockResolvedValueOnce(enabled);
  const wrapper = await show();
  await wrapper.get('[role="switch"]').trigger("click");
  await flushPromises();
  expect(wrapper.get('[role="switch"]').attributes("aria-checked")).toBe("true");
  expect(wrapper.get('[role="alert"]').text()).toContain("Conflict");
});

it("asks once before stopping the selected project", async () => {
  vi.mocked(request).mockResolvedValueOnce(enabled).mockResolvedValueOnce({ requested: 2 });
  const wrapper = await show();
  await wrapper.get(".stop button").trigger("click");
  expect(request).toHaveBeenCalledTimes(1);
  await wrapper.get(".stop .ui-btn--danger").trigger("click");
  await flushPromises();
  expect(request).toHaveBeenLastCalledWith("/api/projects/a/autonomy/stop", { method: "POST" });
  expect(wrapper.get('[role="status"]').text()).toContain("2");
});
