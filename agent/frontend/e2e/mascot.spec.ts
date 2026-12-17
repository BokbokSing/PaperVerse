import { expect, Page, test } from '@playwright/test';

async function openEmptyWorkspace(page: Page): Promise<void> {
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.getByRole('heading', { name: '开始你的第一个纸模项目' })).toBeVisible();
}

async function openActiveWorkspace(page: Page): Promise<void> {
  await openEmptyWorkspace(page);
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await expect(page.locator('.active-workspace')).toHaveAttribute(
    'data-session-id',
    'session-apple-active',
  );
}

test('Xiaobai focuses chat and mirrors waiting, thinking, and completion states', async ({
  page,
}) => {
  await openEmptyWorkspace(page);
  const mascot = page.locator('.mascot__character');
  await expect(mascot).toHaveAttribute('data-motion', 'wave');
  await expect(mascot).toHaveAccessibleName(/纸模小白/);
  await expect(mascot).toHaveAttribute('data-motion', 'waiting', { timeout: 3_000 });
  await page.screenshot({
    path: 'docs/qa/mascot-v3/runtime-waiting.png',
    animations: 'disabled',
  });

  await mascot.click();
  await expect(page.getByRole('textbox', { name: '给 AI 创作助手发送消息' })).toBeFocused();
  await expect(mascot).toHaveAttribute('data-motion', /curious|flutter/);

  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await expect(page.locator('.active-workspace')).toBeVisible();
  const composer = page.getByRole('textbox', { name: '给 AI 创作助手发送消息' });
  await composer.fill('叶片再简化');
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(mascot).toHaveAttribute('data-motion', 'thinking');
  await expect(page.locator('.mascot__bubble')).toContainText('折成清晰的方案');
  await page.screenshot({
    path: 'docs/qa/mascot-v3/runtime-thinking.png',
    animations: 'disabled',
  });

  await expect(page.locator('.chat__conversation')).toHaveAttribute('aria-busy', 'false', {
    timeout: 5_000,
  });
  await expect(mascot).toHaveAttribute('data-motion', 'nod');
});

test('Xiaobai folds to a cube on true idle and unfolds before responding', async ({ page }) => {
  await page.clock.install();
  await openActiveWorkspace(page);
  const mascot = page.locator('.mascot__character');

  await page.clock.fastForward(2_000);
  await page.clock.fastForward(62_000);
  await expect(mascot).toHaveAttribute('data-motion', 'sleep');
  await expect(mascot).toHaveAttribute('data-sleeping', 'true');
  await expect(page.locator('.mascot__bubble')).toContainText('Zzz');
  await page.screenshot({
    path: 'docs/qa/mascot-v3/runtime-sleep.png',
    animations: 'disabled',
  });

  await mascot.hover();
  await page.clock.fastForward(2_000);
  await expect(mascot).toHaveAttribute('data-motion', 'sleep');

  await mascot.click();
  await expect(mascot).toHaveAttribute('data-motion', 'fold');
  await page.clock.fastForward(1_800);
  await expect(mascot).toHaveAttribute('data-motion', 'stretch');
  await expect(page.getByRole('textbox', { name: '给 AI 创作助手发送消息' })).toBeFocused();
});

test('Xiaobai hides as a cube after three equivalent quick activations', async ({ page }) => {
  await page.clock.install();
  await openActiveWorkspace(page);
  const mascot = page.locator('.mascot__character');

  await page.clock.fastForward(2_000);
  await mascot.click();
  await expect(mascot).toHaveAttribute('data-motion', /curious|flutter/);
  const firstReaction = await mascot.getAttribute('data-motion');

  await mascot.press('Enter');
  await expect(mascot).toHaveAttribute('data-motion', firstReaction ?? 'curious');
  await mascot.press('Space');
  await expect(mascot).toHaveAttribute('data-motion', 'fold');
  await expect(mascot).toHaveAttribute('data-hiding', 'true');
  await expect(mascot).toHaveAttribute('data-sleeping', 'false');

  await page.clock.fastForward(1_780);
  await expect(page.locator('.mascot__bubble')).toContainText('藏好啦');
  await page.screenshot({
    path: 'docs/qa/mascot-v3/runtime-hide.png',
    animations: 'disabled',
  });

  await mascot.click();
  await expect(mascot).toHaveAttribute('data-hiding', 'true');
  await page.clock.fastForward(1_600);
  await expect(page.locator('.mascot__bubble')).not.toContainText('藏好啦');
  await page.clock.fastForward(1_780);
  await expect(mascot).toHaveAttribute('data-motion', 'curious');
  await page.clock.fastForward(1_600);
  await expect(mascot).toHaveAttribute('data-hiding', 'false');
  await expect(mascot).toHaveAttribute('data-motion', 'sway');
});

test('Xiaobai uses static state poses when reduced motion is requested', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.clock.install();
  await openActiveWorkspace(page);
  const mascot = page.locator('.mascot__character');

  await page.clock.fastForward(1_000);
  await page.clock.fastForward(61_000);
  await expect(mascot).toHaveAttribute('data-motion', 'sleep');
  const firstFrame = await mascot.getAttribute('data-frame');
  await page.clock.fastForward(5_000);
  await expect(mascot).toHaveAttribute('data-frame', firstFrame ?? '0');
});
