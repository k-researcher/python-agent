import { mount } from "@vue/test-utils";
import { expect, it } from "vitest";
import ModelReasoning from "./ModelReasoning.vue";

it("saves only configured levels and keeps history settings", async () => {
  const value = { supported: true, wire_parameter: "reasoning_effort" as const,
    allowed_efforts: ["low", "high"], default_effort: "low", history: "current_turn" as const };
  const wrapper = mount(ModelReasoning, { props: { value, busy: false } });
  await wrapper.get('input[value="low"]').setValue(false);
  await wrapper.get("button").trigger("click");
  expect(wrapper.emitted("save")![0][0]).toEqual({ ...value, allowed_efforts: ["high"], default_effort: null });
  expect(value.allowed_efforts).toEqual(["low", "high"]);
});

it("requires explicit levels for a new model and offers the binary switch", async () => {
  const wrapper = mount(ModelReasoning, { props: { busy: false } });
  await wrapper.get("select").setValue("reasoning_effort");
  expect(wrapper.get("button").attributes("disabled")).toBeDefined();
  await wrapper.get("select").setValue("enable_thinking");
  await wrapper.get("button").trigger("click");
  expect(wrapper.emitted("save")![0][0]).toMatchObject({ supported: true, wire_parameter: "enable_thinking", allowed_efforts: ["none", "high"] });
});
