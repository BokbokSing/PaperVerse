import { expect, test } from "@playwright/test";
import path from "node:path";

const realInputValue = process.env.LOWPOLY_E2E_REAL_INPUTS || process.env.LOWPOLY_E2E_REAL_INPUT;
const realInputs = realInputValue
  ? realInputValue.split(path.delimiter).filter(Boolean).map((value) => path.resolve(value))
  : [];

test("real workbench exposes honest Gateway, NemoHermes DAG, and capability readiness", async ({ page }) => {
  const consoleErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "提供物体" })).toBeVisible();
  await expect(page.locator("#gateway-health")).not.toHaveText("Gateway 检查中");
  await expect(page.locator("#agent-health")).not.toHaveText("Agent 检查中");
  await expect(page.locator("#capability-health")).not.toHaveText("能力检查中");
  await expect(page.locator("body")).not.toContainText(/fixture|mock artifact/i);

  const closureReady = (await page.locator("#capability-health").getAttribute("class"))?.includes("ready");
  if (closureReady) {
    await expect(page.locator("#start-run")).toBeEnabled();
  } else {
    await expect(page.locator("#start-run")).toBeDisabled();
    await expect(page.locator("#capability-health")).toContainText("能力缺失");
  }
  expect(consoleErrors).toEqual([]);
});


test.describe("real-input product smoke", () => {
  test.skip(!realInputs.length, "Set LOWPOLY_E2E_REAL_INPUT or LOWPOLY_E2E_REAL_INPUTS to execute the real-input browser smoke.");

  test("user-supplied input reaches the local NemoHermes DAG path and can be stopped cleanly", async ({ page }, testInfo) => {
    const consoleErrors = [];
    page.on("console", (message) => {
      if (message.type() === "error") consoleErrors.push(message.text());
    });
    const isVideo = realInputs.length === 1 && /\.(mp4|mov|m4v|webm)$/i.test(realInputs[0]);
    await page.goto("/");
    await expect(page.locator("#start-run")).toBeEnabled();
    await page.getByRole("button", { name: isVideo ? "视频" : "图片", exact: true }).click();
    await page.locator("#source-files").setInputFiles(realInputs);
    await page.locator("#prompt").fill("保持真实主体的形状和关键特征，生成可打印、可剪裁、可拼装的纸模。");
    await page.getByRole("button", { name: "创建项目并开始" }).click();

    await expect(page.locator("#project-id")).not.toHaveText("--");
    await expect(page.locator("#run-id")).not.toHaveText("--");
    const runId = (await page.locator("#run-id").textContent())?.trim();
    expect(runId).toMatch(/^run_/);
    testInfo.annotations.push({ type: "real-run-id", description: runId });
    await expect(page.locator("#agent-timeline")).toContainText("Run handed to NemoHermes DAG", { timeout: 120_000 });
    const gatewayArtifact = page.locator('#asset-list .asset-item[data-artifact-id*=":"]').first();
    await expect(gatewayArtifact).toBeVisible({ timeout: 120_000 });
    const viewButton = gatewayArtifact.locator(".asset-view");
    const downloadLink = gatewayArtifact.locator(".asset-download");
    const viewUrl = await viewButton.getAttribute("data-view-url");
    const downloadUrl = await downloadLink.getAttribute("href");
    expect(viewUrl).toBeTruthy();
    expect(downloadUrl).toBeTruthy();

    const viewResponse = await page.request.get(viewUrl);
    expect(viewResponse.ok()).toBeTruthy();
    expect(viewResponse.headers()["content-disposition"]).toContain("inline");
    expect((await viewResponse.body()).length).toBeGreaterThan(0);

    const downloadResponse = await page.request.get(downloadUrl);
    expect(downloadResponse.ok()).toBeTruthy();
    expect(downloadResponse.headers()["content-disposition"]).toContain("attachment");
    expect((await downloadResponse.body()).length).toBeGreaterThan(0);

    await viewButton.click();
    await expect(page.locator("#evidence-viewer")).not.toContainText('"code": "invalid_request"');
    await expect(page.locator("#evidence-viewer")).not.toContainText("HTTP Error 403");
    await expect(page.locator("body")).not.toContainText(/fixture|mock artifact/i);

    await expect(page.locator("#stop-action")).toBeEnabled();
    await page.locator("#stop-action").click();
    await expect(page.locator("#run-status")).toHaveAttribute("data-status", "cancelled", { timeout: 30_000 });
    await expect(page.locator("#run-status")).toHaveText("已停止");
    await expect(page.locator("#stop-action")).toBeDisabled();

    const stoppedRun = await page.request.get(`/api/v2/runs/${encodeURIComponent(runId)}`);
    expect(stoppedRun.ok()).toBeTruthy();
    expect((await stoppedRun.json()).status).toBe("cancelled");
    expect(consoleErrors).toEqual([]);
  });
});
