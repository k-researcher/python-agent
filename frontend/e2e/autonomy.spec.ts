import { expect, test } from "@playwright/test";
import { expectNoHorizontalOverflow, openApp } from "./helpers";

test("project owners can change each permission independently", async ({ page }, info) => {
  await openApp(page, info);
  let rules = {
    revision: "first", enabled: true, read: "allow", edit: "allow", checks: "allow",
    git_read: "allow", git_index: "allow", git_bulk: "ask", commit: "ask", history: "ask",
    push: "deny", git_reset: "deny", shell: "ask", external: "ask", child: "ask",
    delete: "ask", overwrite: "ask", blocked_programs: [],
  };
  await page.route("**/api/projects/p1/autonomy", route => {
    if (route.request().method() === "PUT") {
      rules = { ...route.request().postDataJSON(), revision: "second" };
    }
    return route.fulfill({ json: rules });
  });
  await page.goto("/settings/autonomy");
  const rows = page.locator("label.rule");
  await expect(rows).toHaveCount(15);
  for (const control of await rows.locator("select").all()) {
    await expect(control.locator("option")).toHaveText(["Разрешить", "Спрашивать", "Запретить"]);
  }
  await expectNoHorizontalOverflow(page);
  if (process.env.AUTONOMY_PREVIEW && info.project.name === "desktop-mint") {
    await page.setViewportSize({ width: 1440, height: 1600 });
    await page.locator(".ui-card").filter({ has: rows.first() }).screenshot({ path: process.env.AUTONOMY_PREVIEW });
  }
  const index = page.getByLabel("Индекс Git · отдельные файлы");
  await expect(index).toHaveValue("allow");
  await index.selectOption("ask");
  await expect.poll(() => rules.git_index).toBe("ask");
  await page.reload();
  await expect(index).toHaveValue("ask");
  await expect(page.getByLabel("Отправка изменений в Git")).toHaveValue("deny");
});
