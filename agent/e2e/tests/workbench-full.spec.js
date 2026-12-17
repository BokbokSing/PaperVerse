import { expect, test } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const matrix = JSON.parse(fs.readFileSync(path.join(here, "..", "coverage-matrix.v1.json"), "utf8"));
const realInputValue = process.env.LOWPOLY_E2E_REAL_INPUTS || process.env.LOWPOLY_E2E_REAL_INPUT || "";
const realInputs = realInputValue.split(path.delimiter).filter(Boolean).map((value) => path.resolve(value));
const reviewRun = process.env.LOWPOLY_E2E_REVIEW_RUN || "";
const productRun = process.env.LOWPOLY_E2E_PRODUCT_RUN || "";
const evidenceRun = process.env.LOWPOLY_E2E_EVIDENCE_RUN || productRun;
const requireAllOutputs = process.env.LOWPOLY_E2E_REQUIRE_ALL_STAGE_OUTPUTS === "1";

async function waitForRuntime(page) {
  await page.goto("/");
  await expect(page.locator("#gateway-health")).not.toHaveText("Gateway 检查中");
  await expect(page.locator("#agent-health")).not.toHaveText("Agent 检查中");
  await expect(page.locator("#capability-health")).not.toHaveText("能力检查中");
}

test("coverage matrix accounts for every static command and validates all entry modes", async ({ page }) => {
  await waitForRuntime(page);
  for (const control of matrix.static_controls) {
    await expect(page.locator(control.selector), `${control.id} is missing`).toHaveCount(1);
  }
  await expect(page.locator("button")).toHaveCount(matrix.static_controls.length);

  const prompt = page.locator("#prompt");
  await page.locator(".mode-button[data-mode='text']").click();
  await prompt.fill("");
  await expect(page.locator("#start-run")).toBeDisabled();
  await prompt.fill("保留主体特征并生成可制作纸模");
  await expect(page.locator("#start-run")).toBeEnabled();

  await page.locator(".mode-button[data-mode='images']").click();
  await expect(page.locator("#file-label")).toHaveText("选择图片");
  await expect(page.locator("#source-files")).toHaveAttribute("accept", "image/*");
  await expect(page.locator("#source-files")).toHaveAttribute("multiple", "");
  await expect(page.locator("#start-run")).toBeDisabled();
  if (realInputs.length) {
    await page.locator("#source-files").setInputFiles(realInputs);
    await expect(page.locator("#selected-files .selected-file")).toHaveCount(realInputs.length);
    await expect(page.locator("#start-run")).toBeEnabled();
  }

  await page.locator(".mode-button[data-mode='video']").click();
  await expect(page.locator("#file-label")).toHaveText("选择视频");
  await expect(page.locator("#source-files")).toHaveAttribute("accept", "video/*");
  await expect(page.locator("#source-files")).not.toHaveAttribute("multiple", "");
  await expect(page.locator("#start-run")).toBeDisabled();

  await page.locator("#execution-profile").selectOption("dgx_cuda");
  await expect(page.locator("#profile-label")).toHaveText("dgx_cuda");
  await page.locator("#execution-profile").selectOption("mac_local");
  await expect(page.locator("#profile-label")).toHaveText("mac_local");

  const stages = [
    ["provide_object", "提供物体", "source"],
    ["confirm_subject", "确认主体", "source"],
    ["inspect_3d", "检查 3D", "model3d"],
    ["design_papercraft", "设计纸模", "document"],
    ["print_assemble", "打印拼装", "document"],
  ];
  for (const [stage, label, mode] of stages) {
    const button = page.locator(`.workflow-step[data-stage='${stage}']`);
    await button.click();
    await expect(button).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("#stage-title")).toHaveText(label);
    await expect(page.locator(`[data-viewer-mode='${mode}']`)).toHaveAttribute("aria-selected", "true");
  }
  for (const mode of ["source", "model3d", "document", "text"]) {
    const button = page.locator(`[data-viewer-mode='${mode}']`);
    await button.click();
    await expect(button).toHaveAttribute("aria-selected", "true");
    await expect(page.locator("#evidence-viewer .viewer-empty")).toBeVisible();
  }

  await expect(page.locator("#approve-action")).toBeDisabled();
  await expect(page.locator("#stop-action")).toBeDisabled();
  await expect(page.locator("#review-panel")).toBeHidden();
  await expect(page.locator("#agent-attest")).toBeHidden();
});

test("persisted real review exposes every review command without mutating it", async ({ page }) => {
  test.skip(!reviewRun, "Set LOWPOLY_E2E_REVIEW_RUN to a persisted real human-review run.");
  await page.goto(`/?run=${encodeURIComponent(reviewRun)}`);
  await expect(page.locator("#review-panel")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#review-continue")).toBeEnabled();
  await expect(page.locator("#review-rerun")).toBeDisabled();
  await page.locator("#review-note").fill("人工检查备注，仅验证控件状态，不提交重跑。");
  await expect(page.locator("#review-rerun")).toBeEnabled();
  const gate = page.locator(".review-gate").first();
  await expect(gate).toBeVisible();
  await gate.click();
  await expect(page.locator("#evidence-viewer")).not.toContainText("HTTP Error 403");
  await expect(page.locator("#review-return")).toBeDisabled();
});

test("persisted real run visibly renders every available evidence class and captures all stages", async ({ page }, testInfo) => {
  test.skip(!evidenceRun, "Set LOWPOLY_E2E_EVIDENCE_RUN or LOWPOLY_E2E_PRODUCT_RUN to a persisted real run.");
  const consoleErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });

  const manifestResponse = await page.request.get(`/api/v2/runs/${encodeURIComponent(evidenceRun)}/viewer-manifest`);
  expect(manifestResponse.ok()).toBeTruthy();
  const manifest = await manifestResponse.json();
  const projectResponse = await page.request.get(`/api/v2/projects/${encodeURIComponent(manifest.project_id)}`);
  expect(projectResponse.ok()).toBeTruthy();
  const project = await projectResponse.json();
  const gatewayJobsResponse = await page.request.get(`/api/v2/runs/${encodeURIComponent(evidenceRun)}/gateway-jobs`);
  expect(gatewayJobsResponse.ok()).toBeTruthy();
  const gatewayJobs = await gatewayJobsResponse.json();
  expect(gatewayJobs.count).toBeGreaterThan(0);

  await page.goto(`/?run=${encodeURIComponent(evidenceRun)}`);
  await expect(page.locator("#run-id")).toHaveText(evidenceRun, { timeout: 30_000 });
  await expect(page.locator(`.mode-button[data-mode='${project.mode}']`)).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#selected-files .selected-file.persisted")).toHaveCount((project.sources || []).length);
  await expect(page.locator("#prompt")).toHaveValue(project.prompt || "");
  await expect(page.locator("#run-status")).toHaveAttribute(
    "data-status",
    /^(awaiting_human_review|awaiting_approval|completed|failed|cancelled)$/,
    { timeout: 30_000 },
  );
  await expect(page.locator("#run-status")).not.toHaveText("运行中");
  await expect(page.locator("#gateway-job-list .gateway-job")).toHaveCount(gatewayJobs.count);
  await expect(page.locator("#gateway-job-count")).toHaveText(String(gatewayJobs.count));

  const textureRoles = ["base_geometry", "texture_map", "textured_geometry"];
  const textureAssets = Object.fromEntries(textureRoles.map((role) => [
    role,
    (manifest.assets || []).find((asset) => asset.artifact_role === role),
  ]));
  for (const role of textureRoles) expect(textureAssets[role], `${role} artifact is required`).toBeTruthy();
  for (const [role, asset] of Object.entries(textureAssets)) {
    await page.locator(`.workflow-step[data-stage='${asset.stage || "inspect_3d"}']`).click();
    const item = page.locator(`.asset-item[data-artifact-id="${asset.asset_id}"]`);
    await expect(item).toBeVisible();
    await item.locator(".asset-view").click();
    if (role === "texture_map") {
      const image = page.locator("#evidence-viewer img.viewer-media");
      await expect(image).toBeVisible();
      await expect.poll(() => image.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
    } else {
      const model = page.locator("#evidence-viewer model-viewer");
      await expect(model).toHaveAttribute("src", asset.view_url);
      await expect.poll(() => model.evaluate((node) => Boolean(node.loaded)), { timeout: 30_000 }).toBeTruthy();
    }
    await page.screenshot({ path: testInfo.outputPath(`texture-role-${role}.png`), fullPage: true });
  }

  const longText = (manifest.assets || []).find((asset) => asset.viewer === "text" && asset.preview_mode === "truncated");
  expect(longText, "a real long text artifact is required for bounded preview coverage").toBeTruthy();
  const previewResponse = await page.request.get(longText.view_url);
  expect(previewResponse.ok()).toBeTruthy();
  expect(previewResponse.headers()["x-content-truncated"]).toBe("true");
  const previewLimit = Number(previewResponse.headers()["x-preview-limit"] || 0);
  const previewBody = await previewResponse.body();
  expect(previewLimit).toBeGreaterThan(0);
  expect(previewBody.length).toBeLessThan(previewLimit + 256);
  const downloadResponse = await page.request.get(longText.download_url);
  expect(downloadResponse.ok()).toBeTruthy();
  expect(downloadResponse.headers()["x-content-truncated"]).toBe("false");
  const downloadBody = await downloadResponse.body();
  expect(downloadBody.length).toBe(Number(longText.size_bytes));
  await page.locator(`.workflow-step[data-stage='${longText.stage || "print_assemble"}']`).click();
  await page.locator(`.asset-item[data-artifact-id="${longText.asset_id}"] .asset-view`).click();
  await expect(page.locator("#evidence-viewer .viewer-preview-notice")).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath("long-text-truncated.png"), fullPage: true });

  const stages = ["provide_object", "confirm_subject", "inspect_3d", "design_papercraft", "print_assemble"];
  for (const stage of stages) {
    const expectedCount = (manifest.assets || []).filter((asset) => (asset.stage || "provide_object") === stage).length;
    await page.locator(`.workflow-step[data-stage='${stage}']`).click();
    await expect(page.locator("#current-stage")).not.toBeEmpty();
    if (expectedCount) await expect(page.locator("#asset-list .asset-item")).toHaveCount(expectedCount);
    else await expect(page.locator("#asset-list")).toContainText("暂无产物");
    if (stage === "provide_object" || stage === "confirm_subject") {
      const image = page.locator("#evidence-viewer img.viewer-media");
      if (await image.count()) {
        await expect.poll(() => image.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
      }
    } else if (stage === "inspect_3d") {
      const model = page.locator("#evidence-viewer model-viewer");
      if (await model.count()) {
        await expect.poll(() => model.evaluate((node) => Boolean(node.loaded)), { timeout: 30_000 }).toBeTruthy();
      }
    } else if (stage === "design_papercraft") {
      const documentImage = page.locator("#evidence-viewer img.viewer-document-image");
      if (await documentImage.count()) {
        await expect.poll(() => documentImage.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
      }
    } else if (stage === "print_assemble") {
      const documentImage = page.locator("#evidence-viewer img.viewer-document-image");
      const frame = page.locator("#evidence-viewer iframe.viewer-frame");
      const report = page.locator("#evidence-viewer pre.viewer-text");
      if (await documentImage.count()) {
        await expect(documentImage).toBeVisible();
        await expect.poll(() => documentImage.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
      } else if (await frame.count()) {
        await expect(frame).toBeVisible();
      } else if (await report.count()) {
        await expect(report).not.toHaveText("加载中");
      }
    }
    await page.screenshot({ path: testInfo.outputPath(`stage-${stage}.png`), fullPage: true });
  }

  const evidenceClasses = ["image", "model3d", "document", "text"];
  for (const viewer of evidenceClasses) {
    const candidates = (manifest.assets || []).filter((item) => item.viewer === viewer);
    const asset = viewer === "model3d"
      ? candidates.find((item) => /paint.*textured|textured.*paint/i.test(String(item.label || "")))
        || candidates.find((item) => /textured/i.test(String(item.label || "")))
        || candidates[0]
      : viewer === "document"
        ? candidates.find((item) => /assembly.*guide.*\.svg$/i.test(String(item.label || "")))
          || candidates.find((item) => /\.html?$/i.test(String(item.label || "")))
          || candidates.find((item) => /\.svg$/i.test(String(item.label || "")))
          || candidates.find((item) => /\.pdf$/i.test(String(item.label || "")))
      : candidates[0];
    if (!asset) continue;
    await page.locator(`.workflow-step[data-stage='${asset.stage || "provide_object"}']`).click();
    await page.locator(`.asset-item[data-artifact-id="${asset.asset_id}"] .asset-view`).click();
    if (viewer === "image") {
      const image = page.locator("#evidence-viewer img.viewer-media");
      await expect(image).toBeVisible();
      await expect.poll(() => image.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
    } else if (viewer === "model3d") {
      const model = page.locator("#evidence-viewer model-viewer");
      await expect(model).toBeVisible();
      await expect(model).toHaveAttribute("src", asset.view_url);
      await expect.poll(() => model.evaluate((node) => Boolean(node.loaded)), { timeout: 30_000 }).toBeTruthy();
    } else if (viewer === "document") {
      if (/\.svg$/i.test(String(asset.label || ""))) {
        const image = page.locator("#evidence-viewer img.viewer-document-image");
        await expect(image).toBeVisible();
        await expect(image).toHaveAttribute("src", asset.view_url);
        await expect.poll(() => image.evaluate((node) => node.complete && node.naturalWidth > 0)).toBeTruthy();
      } else {
        const frame = page.locator("#evidence-viewer iframe.viewer-frame");
        await expect(frame).toBeVisible();
        await expect(frame).toHaveAttribute("src", asset.view_url);
      }
    } else {
      const report = page.locator("#evidence-viewer pre.viewer-text");
      await expect(report).toBeVisible();
      await expect(report).not.toHaveText("加载中");
      await expect(report).not.toContainText("无法查看");
    }
    await expect(page.locator("#evidence-viewer")).not.toContainText("HTTP Error 403");
    await page.screenshot({ path: testInfo.outputPath(`viewer-${viewer}.png`), fullPage: true });
  }

  expect(consoleErrors).toEqual([]);
});

test("strict product evidence contains every real output class", async ({ page }) => {
  if (!productRun) {
    if (requireAllOutputs) throw new Error("LOWPOLY_E2E_PRODUCT_RUN is required for strict all-stage output coverage");
    test.skip(true, "Set LOWPOLY_E2E_PRODUCT_RUN to a completed real product run.");
  }
  const response = await page.request.get(`/api/v2/runs/${encodeURIComponent(productRun)}/viewer-manifest`);
  expect(response.ok()).toBeTruthy();
  const manifest = await response.json();
  const classes = new Set();
  for (const asset of manifest.assets || []) {
    const label = String(asset.label || "").toLowerCase();
    if (String(asset.asset_id || "").startsWith("source_")) classes.add("source");
    else if (asset.viewer === "image") classes.add("image");
    if (asset.viewer === "model3d") classes.add("model3d");
    if (asset.viewer === "document") classes.add("document");
    if (asset.viewer === "text") classes.add("report");
    if (/manual|assembly/.test(label)) classes.add("manual");
    if (/package|\.zip$/.test(label)) classes.add("package");
    if (asset.view_url) {
      const view = await page.request.get(asset.view_url);
      expect(view.ok(), `view failed for ${asset.asset_id}`).toBeTruthy();
    }
    if (asset.download_url) {
      const download = await page.request.get(asset.download_url);
      expect(download.ok(), `download failed for ${asset.asset_id}`).toBeTruthy();
    }
  }
  const textureRoles = new Set((manifest.assets || []).map((asset) => asset.artifact_role));
  expect(textureRoles.has("base_geometry")).toBeTruthy();
  expect(textureRoles.has("texture_map")).toBeTruthy();
  expect(textureRoles.has("textured_geometry")).toBeTruthy();
  expect([...classes].sort()).toEqual([...matrix.required_output_classes].sort());
});
