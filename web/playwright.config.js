import { defineConfig } from "@playwright/test";

const repository =
  process.env.GITHUB_REPOSITORY?.split("/")[1] || "physics-informed-dmdc";
const basePath = process.env.GITHUB_PAGES === "true" ? `/${repository}/` : "";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  timeout: 240_000,
  expect: { timeout: 30_000 },
  reporter: "list",
  outputDir: "/tmp/dmdc-playwright-results",
  use: {
    baseURL: `http://127.0.0.1:4181${basePath}`,
    browserName: "chromium",
    headless: true,
    trace: "retain-on-failure",
  },
  webServer: {
    command:
      "VITE_TEST_HOOKS=true npm run build && npm run preview -- --host 127.0.0.1 --port 4181",
    url: "http://127.0.0.1:4181",
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
