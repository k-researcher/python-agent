import { expect, test } from "@playwright/test";
import {
  expectNoHorizontalOverflow, installRoutes, installWsMock, mockConfig,
  panelStateForWidth, seedApp, themeOf, viewportWidthOf,
} from "./helpers";

for (const mode of ["structured", "dialogue"] as const) {
  test(`renders team Markdown in ${mode} mode`, async ({ page }, info) => {
    await seedApp(page, themeOf(info), panelStateForWidth(viewportWidthOf(info)));
    await installRoutes(page);
    await installWsMock(page);
    await page.route("**/api/config/public", (route) =>
      route.fulfill({ json: { ...mockConfig, team_enabled: true, models_checksum: "revision" } }));
    const room = {
      goal: "Задача", id: "room", status: "completed", active: false, round: 1, version: 4, mode,
      profiles: { analyst: "default", critic: "fast", lead: "default" },
      events: [
        {
          role: "analyst", kind: mode === "structured" ? "analysis" : "share", seq: 1,
          text: "### Довод\n\n**Важно**\n\n- Проверка\n\n[Источник](https://example.com)\n\n<img src=x onerror=alert(1)>",
        },
        {
          role: "lead", kind: "draft", seq: 2,
          text: "**Вывод**\n\n| Показатель | Значение |\n| --- | --- |\n| Сумма | 42 |\n\n```text\nresult\n```",
        },
        { role: "critic", kind: "review", seq: 3, text: "Принято", responds_to: [2], verdict: "accept" },
      ],
    };
    await page.route("**/api/projects/p1/team", (route) => route.fulfill({ json: [room] }));
    await page.route("**/api/projects/p1/team/room", (route) => route.fulfill({ json: room }));
    await page.goto("/team/p1");

    const feed = page.locator(".feed");
    await expect(feed.getByRole("heading", { name: "Довод" })).toBeVisible();
    await expect(feed.locator(".markdown-body strong")).toHaveText("Важно");
    await expect(feed.locator(".markdown-body li")).toHaveText("Проверка");
    await expect(feed.getByRole("link", { name: "Источник" })).toHaveAttribute("rel", "noopener noreferrer");
    await expect(feed.locator(".markdown-body img")).toHaveCount(0);
    const answer = page.locator("article.answer");
    await expect(answer.locator(".markdown-body strong")).toHaveText("Вывод");
    await expect(answer.getByRole("cell", { name: "Сумма" })).toBeVisible();
    await expect(answer.locator("pre code")).toContainText("result");
    await expect(answer.getByRole("button", { name: "Копировать" })).toBeVisible();
    await expect(feed.getByText("Вывод", { exact: true })).toHaveCount(0);
    await expectNoHorizontalOverflow(page);
  });
}
