import { expect, test } from "@playwright/test";
import {
  assertThemeApplied, expectNoHorizontalOverflow, installRoutes, installWsMock, mockConfig,
  panelStateForWidth, seedApp, themeOf, viewportWidthOf,
} from "./helpers";

test("team requires consent and shows only the checked draft after reload", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  await page.route("**/api/config/public", (route) =>
    route.fulfill({ json: { ...mockConfig, team_enabled: true, models_checksum: "revision" } }));
  let starts = 0;
  const room = {
    goal: "Сравни варианты", id: "room", status: "completed", active: false, version: 6,
    profiles: { analyst: "default", critic: "fast", lead: "default" },
    events: [
      { role: "analyst", kind: "analysis", seq: 2, text: "Довод" },
      { role: "critic", kind: "challenge", seq: 3, text: "Возражение" },
      { role: "lead", kind: "draft", seq: 5, text: "Вывод" },
      { role: "critic", kind: "review", seq: 6, text: "Обосновано", responds_to: [5], verdict: "accept" },
    ],
  };
  await page.route("**/api/projects/p1/team", async (route) => {
    if (route.request().method() === "POST") {
      starts++;
      expect(route.request().postDataJSON()).toMatchObject({
        ...room.profiles, goal: room.goal, share: true, revision: "revision",
      });
      return route.fulfill({ json: room });
    }
    await route.fulfill({ json: starts ? [room] : [] });
  });
  await page.route("**/api/projects/p1/team/room", (route) => route.fulfill({ json: room }));
  await page.goto("/");
  if (width <= 760) await page.locator('[data-toggle="left"]').click();
  await page.getByRole("button", { name: "Командная работа" }).click();
  await expect(page.getByRole("heading", { name: "Командная работа" })).toBeVisible();
  await assertThemeApplied(page, themeOf(info));
  await expectNoHorizontalOverflow(page);
  const start = page.getByRole("button", { name: "Начать обсуждение" });
  await page.getByLabel("Общая задача").fill(room.goal);
  await expect(start).toBeDisabled();
  const share = page.getByRole("checkbox", { name: /Разрешаю передать/ });
  await share.check();
  await page.getByLabel("Критик", { exact: true }).selectOption("default");
  await expect(start).toBeDisabled();
  await page.getByLabel("Критик", { exact: true }).selectOption("fast");
  await expect(share).not.toBeChecked();
  await share.check();
  await start.click();
  await expect(page.getByText("Итог после проверки")).toBeVisible();
  await expect(page.getByText("Вывод", { exact: true })).toHaveCount(1);
  await page.reload();
  await expect(page.getByText("Возражение", { exact: true })).toBeVisible();
  await expectNoHorizontalOverflow(page);
  expect(starts).toBe(1);
});

/** With UI_SHOTS_DIR set, the page is kept outside the repository for a visual check. */
async function keepShot(page: import("@playwright/test").Page, info: import("@playwright/test").TestInfo, name: string) {
  const dir = process.env.UI_SHOTS_DIR;
  if (dir) await page.screenshot({ path: `${dir}/${name}-${info.project.name}.png`, fullPage: true });
}

test("team continues in the same room and asks one participant, each after a new consent", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  await page.route("**/api/config/public", (route) =>
    route.fulfill({ json: { ...mockConfig, team_enabled: true, models_checksum: "revision" } }));
  const profiles = { analyst: "default", critic: "fast", lead: "default" };
  const keys = { team: "team-key", analyst: "analyst-key", critic: "critic-key", lead: "lead-key" };
  const first = [
    { role: "analyst", kind: "analysis", seq: 2, round: 1, text: "Довод" },
    { role: "critic", kind: "challenge", seq: 3, round: 1, text: "Возражение" },
    { role: "lead", kind: "draft", seq: 4, round: 1, text: "Вывод" },
    { role: "critic", kind: "review", seq: 5, round: 1, text: "Обосновано", responds_to: [4], verdict: "accept" },
  ];
  const second = [
    ...first,
    { role: "user", kind: "followup", seq: 6, round: 2, text: "Оцени риски по срокам" },
    { role: "lead", kind: "draft", seq: 7, round: 2, text: "Вывод второй" },
    { role: "critic", kind: "review", seq: 8, round: 2, text: "Теперь учтено", responds_to: [7], verdict: "accept" },
  ];
  const withAnswer = [
    ...second,
    { role: "user", kind: "question", seq: 9, round: 2, to: "critic", text: "Почему принято?" },
    { role: "critic", kind: "answer", seq: 10, round: 2, text: "Совпадает с критерием", responds_to: [9] },
  ];
  const settled = (events: unknown[], extra: object = {}) => ({
    goal: "Сравни варианты", id: "room", status: "completed", active: false,
    version: (events.at(-1) as { seq: number }).seq + 1, profiles, events,
    round: 2, rounds_left: 2, questions_left: 12, consent: keys, issues: {}, ...extra,
  });
  const running = (status: string, events: unknown[]) => ({
    ...settled(events), status, active: true, consent: undefined, issues: undefined,
  });
  let current: object = settled(first, { round: 1, rounds_left: 3 });
  const sent: Record<string, unknown>[] = [];
  await page.route("**/api/projects/p1/team", (route) =>
    route.fulfill({ json: [{ id: "room", goal: "Сравни варианты", status: "completed" }] }));
  await page.route("**/api/projects/p1/team/room**", async (route) => {
    const request = route.request();
    const action = new URL(request.url()).pathname.split("/").at(-1);
    if (request.method() !== "POST") {
      // The server answers a running room at once and a finished one when its run is over.
      await new Promise((done) => setTimeout(done, 40));
      return route.fulfill({ json: current });
    }
    sent.push({ action, ...request.postDataJSON() });
    // The user's message is in the history at once. The run lasts until the test ends it.
    current = action === "continue"
      ? running("parallel", second.slice(0, first.length + 1))
      : running("question", withAnswer.slice(0, second.length + 1));
    return route.fulfill({ json: current });
  });
  await page.goto("/");
  if (width <= 760) await page.locator('[data-toggle="left"]').click();
  await page.getByRole("button", { name: "Командная работа" }).click();
  await expect(page.getByText("Итог после проверки")).toBeVisible();
  await expect(page.getByText("Вывод", { exact: true })).toHaveCount(1);
  await expect(page.getByText("Раунд 1")).toHaveCount(0);

  // Continuation needs its own consent.
  const continueButton = page.getByRole("button", { name: "Продолжить", exact: true });
  await page.getByLabel("Что изменить, добавить или учесть дальше?").fill("Оцени риски по срокам");
  await expect(continueButton).toBeDisabled();
  await page.getByRole("checkbox", { name: /Разрешаю передать задачу, уточнения и ответы между выбранными/ }).check();
  await continueButton.click();
  // While the round runs there is no verified result and the old approval is not shown.
  await expect(page.getByText("Итог после проверки")).toHaveCount(0);
  await expect(page.getByText("Вывод", { exact: true })).toHaveCount(1);
  await expect(page.getByRole("button", { name: "Остановить" })).toBeVisible();
  current = settled(second, { questions_left: 12 });
  await expect(page.getByText("Раунд 1")).toBeVisible();
  await expect(page.getByText("Раунд 2")).toBeVisible();
  await expect(page.getByText("Итог после проверки")).toBeVisible();
  await expect(page.getByText("Вывод второй", { exact: true })).toHaveCount(1);
  await expect(page.getByText("Вывод", { exact: true })).toHaveCount(1);
  await expect(page.getByText(/Осталось раундов: 2/)).toBeVisible();
  expect(sent[0]).toMatchObject({
    action: "continue", text: "Оцени риски по срокам", revision: "revision", share: true, consent: "team-key",
  });
  expect(typeof sent[0].request_id).toBe("string");

  // A question goes to one participant. Another addressee needs another consent.
  const askButton = page.getByRole("button", { name: "Спросить" });
  await page.getByLabel("Вопрос", { exact: true }).fill("Почему принято?");
  await page.getByRole("checkbox", { name: /Разрешаю передать вопрос и материалы только профилю «fast»/ }).check();
  await page.getByRole("radio", { name: "Аналитик" }).check();
  await expect(page.getByRole("checkbox", { name: /только профилю «default»/ })).not.toBeChecked();
  await page.getByRole("radio", { name: "Критик" }).check();
  await expect(page.getByRole("checkbox", { name: /только профилю «fast»/ })).not.toBeChecked();
  await expect(askButton).toBeDisabled();
  await page.getByRole("checkbox", { name: /только профилю «fast»/ }).check();
  await askButton.click();
  await expect(page.getByRole("button", { name: "Остановить" })).toBeVisible();
  current = settled(withAnswer, { questions_left: 11 });
  await expect(page.getByText("Вопрос критику")).toBeVisible();
  await expect(page.getByText("Ответ критика")).toBeVisible();
  await expect(page.getByText("Совпадает с критерием")).toHaveCount(1);
  // The answer of one participant is not a verified result.
  await expect(page.getByText("Итог после проверки")).toBeVisible();
  await expect(page.getByText("Вывод второй", { exact: true })).toHaveCount(1);
  expect(sent[1]).toMatchObject({
    action: "ask", role: "critic", text: "Почему принято?", share: true, consent: "critic-key",
  });
  expect(sent).toHaveLength(2);
  await assertThemeApplied(page, themeOf(info));
  await expectNoHorizontalOverflow(page);
  await keepShot(page, info, "team-continued");
});

test("свободный диалог с уточнением для участника во время обсуждения", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  await page.route("**/api/config/public", (route) =>
    route.fulfill({ json: { ...mockConfig, team_enabled: true, models_checksum: "revision",
      llm_profiles: mockConfig.llm_profiles.map(m => ({ ...m, team_dialogue_steps: 100 })) } }));
  const goal = "Как проверить совпадение имён?";
  const room = {
    goal, id: "room", status: "dialogue", mode: "dialogue", active: true, round: 1, version: 3,
    profiles: { analyst: "default", critic: "fast", lead: "default" },
    events: [
      { role: "system", kind: "dialogue", seq: 1, text: "" },
      { role: "analyst", kind: "ask", seq: 2, to: "critic", text: "Как учесть повторы?" },
      { role: "lead", kind: "share", seq: 3, to: "all", text: "Проверим примеры" },
    ],
  };
  let started = false;
  let current: object = room;
  await page.route("**/api/projects/p1/team", async (route) => {
    if (route.request().method() === "GET") return route.fulfill({ json: started ? [room] : [] });
    expect(route.request().postDataJSON()).toMatchObject({ goal, mode: "dialogue", steps: 100, share: true });
    started = true;
    await route.fulfill({ json: room });
  });
  await page.route("**/api/projects/p1/team/room**", async (route) => {
    if (route.request().method() === "POST") {
      expect(route.request().url()).toMatch(/\/notes$/);
      expect(route.request().postDataJSON()).toMatchObject({ text: "Учти порядок", to: "critic" });
      current = {
        ...room, status: "completed", active: false, version: 7,
        events: [
          ...room.events,
          { role: "user", kind: "note", seq: 4, to: "critic", text: "Учти порядок" },
          { role: "critic", kind: "peer_answer", seq: 5, to: "analyst", reply_to: 2, text: "Считай вхождения" },
          { role: "lead", kind: "draft", seq: 6, text: "Сверить количество вхождений каждого слова" },
          { role: "critic", kind: "review", seq: 7, responds_to: [3, 4, 6], verdict: "accept", text: "Верно" },
        ],
      };
    } else {
      await new Promise((done) => setTimeout(done, 50));
    }
    await route.fulfill({ json: current });
  });
  await page.goto("/team/p1");
  await page.getByLabel("Общая задача").fill(goal);
  const share = page.getByRole("checkbox", { name: /Разрешаю передать/ });
  await share.check();
  await page.getByRole("button", { name: "Свободный диалог" }).click();
  await expect(share).not.toBeChecked();
  await expect(share).toHaveAccessibleName(/До 100 шагов за раунд\.$/);
  await share.check();
  await page.getByRole("button", { name: "Начать обсуждение" }).click();
  await expect(page.getByText("Ожидает ответа")).toBeVisible();
  await expect(page.getByLabel("Адресат")).toHaveValue("all");
  await page.getByLabel("Адресат").selectOption("critic");
  await page.getByLabel("Сообщение команде").fill("Учти порядок");
  await expectNoHorizontalOverflow(page);
  await keepShot(page, info, "dialogue");
  await page.getByLabel("Передать уточнение").click();
  await expect(page.getByText("Получен ответ")).toBeVisible();
  await expect(page.getByText("Ответ на вопрос №2")).toBeVisible();
  await expect(page.getByText("Уточнение критику")).toBeVisible();
  await expect(page.locator("article.answer")).toContainText("Сверить количество");
  await expectNoHorizontalOverflow(page);
});

test("после исчерпания квоты замена требует нового согласия", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  await page.route("**/api/config/public", route => route.fulfill({ json: {
    ...mockConfig, team_enabled: true, models_checksum: "revision",
    llm_profiles: [...mockConfig.llm_profiles,
      { name: "reserve", model: "model-c", destination: "second.invalid", configured: true }],
  } }));
  const room = {
    id: "room", goal: "Проверить расчёт", status: "error", active: false, version: 3, mode: "dialogue",
    profiles: { analyst: "default", critic: "fast", lead: "default" },
    round: 1, rounds_left: 3, questions_left: 12, consent: { team: "original" }, steps: 12,
    events: [{ seq: 2, kind: "error", role: "system", text: "Критик · fast — исчерпана квота." }],
  };
  const sent: object[] = [];
  await page.route("**/api/projects/p1/team", route => route.fulfill({ json: [room] }));
  await page.route("**/api/projects/p1/team/room", route => route.fulfill({ json: room }));
  await page.route("**/team/room/preview", route => {
    expect(route.request().postDataJSON()).toEqual({ ...room.profiles, critic: "reserve" });
    return route.fulfill({ json: { consent: { team: "updated" }, steps: 100 } });
  });
  await page.route("**/team/room/continue", route => {
    sent.push(route.request().postDataJSON());
    return route.fulfill({ json: { ...room, version: 4, profiles: { ...room.profiles, critic: "reserve" } } });
  });
  await page.goto("/team/p1");
  await expect(page.getByText(/исчерпана квота/)).toBeVisible();
  const form = page.getByRole("region", { name: "Продолжить обсуждение" });
  const check = form.getByRole("checkbox");
  await form.getByRole("textbox").fill("Заверши проверку");
  await check.check();
  await form.getByText("Изменить состав").click();
  await form.getByRole("combobox", { name: "Критик" }).selectOption("reserve");
  await expect(check).toHaveAccessibleName(/second.invalid.*До 100 шагов/);
  await expect(check).not.toBeChecked();
  const button = form.getByRole("button", { name: "Продолжить" });
  await expect(button).toBeDisabled();
  expect(sent).toHaveLength(0);
  await expectNoHorizontalOverflow(page);
  await form.scrollIntoViewIfNeeded();
  await keepShot(page, info, "replacement");
  await check.check();
  await button.click();
  await expect.poll(() => sent.length).toBe(1);
  expect(sent[0]).toMatchObject({ profiles: { ...room.profiles, critic: "reserve" },
    text: "Заверши проверку", consent: "updated", share: true });
});

test("своя роль, повторное назначение и итог без проверки", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  const profiles = mockConfig.llm_profiles.map(m => ({ ...m, team_dialogue_steps: 18 }));
  await page.route("**/api/config/public", route => route.fulfill({ json: {
    ...mockConfig, llm_profiles: profiles, team_enabled: true, models_checksum: "revision",
  } }));
  const roles = ["analyst", "critic", "lead"].map((id, i) => ({
    id, name: ["Аналитик", "Критик", "Ведущий"][i], instruction: "Проверь", builtin: true, version: 1,
  }));
  await page.route("**/api/projects/p1/team/roles", route => {
    if (route.request().method() === "GET") return route.fulfill({ json: roles });
    expect(route.request().postDataJSON()).toEqual({ name: "Логист", instruction: "Рассчитай маршрут" });
    return route.fulfill({ status: 201, json: { id: "logistics", version: 1, ...route.request().postDataJSON() } });
  });
  let calls = 0;
  await page.route("**/api/projects/p1/team", route => {
    if (route.request().method() === "GET") return route.fulfill({ json: [] });
    const { lineup, goal, steps } = route.request().postDataJSON();
    calls++;
    expect(steps).toBe(18);
    expect(lineup.members.map((m: { role:string }) => m.role)).toEqual(["analyst","critic","lead","logistics","logistics"]);
    expect(lineup.writer).toBe("m4");
    expect(lineup.reviewer).toBeNull();
    expect(JSON.stringify(lineup)).not.toContain("Рассчитай маршрут");
    return route.fulfill({ json: {
      id: "custom", goal, lineup, profiles: { m1:"default", m2:"fast", m3:"default", m4:"default", m5:"fast" },
      active:false, version:8, mode:"dialogue", status:"unverified", round:1,
      titles:{ m1:"Аналитик", m2:"Критик", m3:"Ведущий", m4:"Логист", m5:"Логист" },
      events:[{ seq:8, round:1, role:"m4", kind:"draft", text:"Нужно три рейса" }],
    } });
  });
  await page.goto("/team/p1");
  await page.getByRole("button", { name:"Свободный диалог" }).click();
  await page.getByLabel("Общая задача").fill("Сколько рейсов потребуется?");
  const consent = page.getByRole("checkbox", { name:/Разрешаю передать/ });
  await consent.check();
  await page.getByLabel("Название роли").fill("Логист");
  await page.getByLabel("Системная инструкция").fill("Рассчитай маршрут");
  await page.getByRole("button", { name:"Сохранить и добавить" }).click();
  await expect(page.getByLabel("Роль m4", { exact:true })).toHaveValue("logistics");
  await expect(consent).not.toBeChecked();
  await page.getByRole("button", { name:"Добавить участника" }).click();
  await page.getByLabel("Роль m5", { exact:true }).selectOption("logistics");
  await page.getByLabel("Модель m5").selectOption("fast");
  const author = page.getByLabel("Кто подготовит итог");
  const reviewer = page.getByLabel("Кто проверит итог");
  await author.selectOption({ index:0 });
  await expect(reviewer).toBeDisabled();
  await author.selectOption("m4");
  await expect(reviewer).toBeEnabled();
  await expectNoHorizontalOverflow(page);
  await page.locator(".lineup").scrollIntoViewIfNeeded();
  await keepShot(page, info, "roles");
  await consent.check();
  await page.getByRole("button", { name:"Начать обсуждение" }).click();
  await expect(page.locator("article.answer")).toContainText("Итог без проверки");
  await expect(page.getByText("Итог после проверки")).toHaveCount(0);
  await expect(page.getByText("Нужно три рейса")).toHaveCount(1);
  expect(calls).toBe(1);
});


test("team sources, dynamic mentions and unlimited free profiles", async ({ page }, info) => {
  const width = viewportWidthOf(info);
  await seedApp(page, themeOf(info), panelStateForWidth(width));
  await installRoutes(page);
  await installWsMock(page);
  const profiles = ["Atlas", "North", "Elm","River"].map(name=>({name,model:name,configured:true,team_free:true,destination:"example.org"}));
  await page.route("**/api/config/public", route => route.fulfill({json:{
    ...mockConfig,team_enabled:true,models_checksum:"revision",llm_profiles:profiles,
  }}));
  await page.route("**/api/projects/p1/team/directory", route=>route.fulfill({json:{path:route.request().postDataJSON().value}}));
  await page.route("**/api/projects/p1/team/link", route=>route.fulfill({json:{name:"example.org",text:"https://example.org/api/payments\nAPI",kind:"Страница"}}));
  await page.route("**/api/projects/p1/team/attachment", route=>route.fulfill({json:{name:"events.csv",text:"id,amount",kind:"Текст"}}));
  let received = false;
  await page.route("**/api/projects/p1/team", route=>{
    if(route.request().method()==="GET") return route.fulfill({json:[]});
    expect(route.request().postDataJSON()).toMatchObject({
      recovery:{minutes:null,retries:2,allow_fallback:true,fallback:{critic:"River"}},
      project_context:true,project_access:"review",unlimited:true,
      directories:["/work/contracts","/work/tests"], directory_access:["read","auto"],
      copy_access:["read","read"],goal:"@North проверьте повторное зачисление платежа.",
    });
    received=true;
    return route.fulfill({json:{id:"ok",goal:"Задача",status:"completed",version:1,active:false,
      profiles:{analyst:"Atlas",critic:"North",lead:"Elm"},events:[]}});
  });
  await page.goto("/team/p1");
  await expect(page.getByLabel("Проект · Demo project")).toBeChecked();
  const goal=page.getByLabel("Общая задача");
  await goal.fill("@No");
  await page.getByRole("button",{name:/@North/}).click();
  await goal.pressSequentially(" проверьте повторное зачисление платежа.");
  await page.getByLabel("Доступ к проекту").selectOption("review");
  const consent=page.getByRole("checkbox",{name:/Разрешаю передать задачу/});
  await consent.check();
  for(const folder of ["/work/contracts","/work/tests"]){
    await page.getByRole("button",{name:"Папка по пути"}).click();
    await page.getByLabel("Путь к папке").fill(folder);
    await page.getByRole("button",{name:"Добавить папку"}).click();
    await expect(page.getByText(folder,{exact:true})).toBeVisible();
  }
  await expect(consent).not.toBeChecked();
  await page.getByLabel("Доступ · /work/tests").selectOption("auto");
  await page.locator('input[type=file]').last().setInputFiles({name:"events.csv",mimeType:"text/csv",buffer:Buffer.from("id,amount")});
  await expect(page.getByText("events.csv")).toBeVisible();
  await page.getByRole("button",{name:"Ссылка",exact:true}).click();
  await page.getByLabel("Адрес страницы").fill("https://example.org");
  await page.getByRole("button",{name:"Загрузить страницу"}).click();
  await expect(page.getByText("https://example.org/api/payments", {exact:true})).toBeVisible();
  await expect(page.getByText(/До готовности или остановки/)).toBeVisible();
  await page.getByText("Время и восстановление",{exact:true}).click();
  await page.getByLabel("Использовать резерв при временном сбое").check();
  await page.getByLabel("Резерв · Критик",{exact:true}).selectOption("River");
  const grant=page.getByRole("checkbox",{name:/Разрешаю передать материалы и историю/});
  await grant.check();
  const minutes=page.getByLabel("Время обсуждения за раунд");
  await minutes.selectOption("15");
  await expect(grant).not.toBeChecked();
  await minutes.selectOption({label:"Без ограничения"});
  await grant.check();
  await expectNoHorizontalOverflow(page);
  if(process.env.TEAM_PREVIEW && info.project.name==="desktop-mint") {
    await page.setViewportSize({ width:1700, height:900 });
    await consent.check();
    await page.locator(".recovery").screenshot({path:process.env.TEAM_PREVIEW});
  }
  await consent.check();
  await page.getByRole("button",{name:"Начать обсуждение"}).click();
  await expect.poll(()=>received).toBe(true);
});


test("отображает подтверждённый вариант и применяет просмотренную правку однократно", async ({page}, info)=>{
  await seedApp(page,themeOf(info),panelStateForWidth(viewportWidthOf(info)));
  await installRoutes(page);
  await installWsMock(page);
  await page.route("**/api/config/public",route=>route.fulfill({json:{...mockConfig,team_enabled:true}}));
  const room={
    goal:"Исправить сумму", id:"room", status:"completed", active:false, version:6,
    profiles:{analyst:"default",critic:"fast",lead:"default"},
    events:[
      {kind:"draft",role:"lead",seq:5,text:"```team-edit\n[]\n```\nПояснение",patches:[{access:"review",path:"calc.py",diff:"-x=1\n+x=2"}]},
      {kind:"review",role:"critic",seq:6,text:"Верно",verdict:"accept",responds_to:[5]},
    ],
  };
  await page.route("**/api/projects/p1/team",route=>route.fulfill({json:[room]}));
  await page.route("**/api/projects/p1/team/room",route=>route.fulfill({json:room}));
  await page.route("**/api/projects/p1/team/room/apply",route=>{
    expect(route.request().postDataJSON()).toMatchObject({draft:5,index:0,version:6});
    return route.fulfill({json:{...room,version:7,events:[...room.events,
      {kind:"applied",role:"system",text:"Правка применена.",seq:7,applied:[{draft:5,index:0}]},
    ]}});
  });
  await page.goto("/team/p1");
  await expect(page.getByText("Пояснение",{exact:true})).toBeVisible();
  await expect(page.getByText(/\+x=2/)).toBeVisible();
  await page.getByRole("button",{name:"Применить правку"}).click();
  await expect(page.getByText("calc.py · Применено")).toBeVisible();
  await expect(page.getByRole("button",{name:"Применить правку"})).toHaveCount(0);
});
