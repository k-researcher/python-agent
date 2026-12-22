import { defineConfig } from "@playwright/test";

const baseURL = process.env.UI_E2E_BASE_URL ?? "http://127.0.0.1:8097";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: true,
  reporter: [["list"]],
  snapshotPathTemplate:
    "{testDir}/__screenshots__/{projectName}/{testFilePath}/{arg}{ext}",
  use: {
    baseURL,
    browserName: "chromium",
    // Mocked routes do not see requests that a service worker answers; the PWA test allows them.
    serviceWorkers: "block",
    deviceScaleFactor: 1,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "retain-on-failure",
  },
  projects: Object.entries({
    desktop: { width: 1440, height: 900 },
    laptop: { width: 1100, height: 800 },
    tablet: { width: 760, height: 800 },
    mobile: { width: 390, height: 844 },
  }).flatMap(([size, viewport]) =>
    (["light", "dark", "mint"] as const).map((theme) => ({
      name: `${size}-${theme}`,
      use: { viewport, colorScheme: theme === "light" ? "light" as const : "dark" as const },
    })),
  ),
});
