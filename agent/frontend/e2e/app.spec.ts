import { expect, Locator, Page, test } from '@playwright/test';

const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAF/gL+Br1zWQAAAABJRU5ErkJggg==',
  'base64',
);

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

async function expectNoViewportOverflow(page: Page): Promise<void> {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(0);
}

async function expectShellRegionsDoNotOverlap(page: Page): Promise<void> {
  const boxes = await page.evaluate(() => {
    const rect = (selector: string) => {
      const element = document.querySelector(selector);
      if (!element) {
        throw new Error(`Missing region: ${selector}`);
      }
      const box = element.getBoundingClientRect();
      return { left: box.left, top: box.top, right: box.right, bottom: box.bottom };
    };
    return {
      sidebar: rect('.app-shell__sidebar'),
      toolbar: rect('.app-shell__toolbar'),
      workspace: rect('.app-shell__workspace'),
      chat: rect('pv-chat-panel'),
    };
  });

  expect(boxes.sidebar.right).toBeLessThanOrEqual(boxes.toolbar.left);
  expect(boxes.toolbar.bottom).toBeLessThanOrEqual(boxes.workspace.top);
  expect(boxes.workspace.right).toBeLessThanOrEqual(boxes.chat.left);
}

async function expectRenderedImagesReady(page: Page): Promise<void> {
  await expect
    .poll(() =>
      page.locator('img:visible').evaluateAll((images) =>
        images.every((image) => {
          const element = image as HTMLImageElement;
          return element.hasAttribute('alt') && element.complete && element.naturalWidth > 0;
        }),
      ),
    )
    .toBe(true);
}

async function expectWorkshopSceneAligned(dialog: Locator): Promise<void> {
  const boxes = await dialog.evaluate((element) => {
    const rect = (target: Element) => {
      const bounds = target.getBoundingClientRect();
      return { left: bounds.left, right: bounds.right, top: bounds.top, bottom: bounds.bottom };
    };
    const scene = element.querySelector('.workshop-scene');
    const title = element.querySelector('#workshop-scene-title');
    if (!scene || !title) {
      throw new Error('Workshop scene geometry is unavailable.');
    }
    return {
      dialog: rect(element),
      scene: rect(scene),
      title: rect(title),
      scrollLeft: (element as HTMLElement).scrollLeft,
      viewportScrollX: window.scrollX,
    };
  });

  expect(boxes.scrollLeft).toBe(0);
  expect(boxes.viewportScrollX).toBe(0);
  expect(boxes.scene.left).toBeGreaterThanOrEqual(boxes.dialog.left - 1);
  expect(boxes.scene.right).toBeLessThanOrEqual(boxes.dialog.right + 1);
  expect(boxes.title.left).toBeGreaterThanOrEqual(boxes.dialog.left);
}

async function expectWorkshopRenderProfile(
  canvas: Locator,
  mode: 'embedded' | 'fullscreen',
): Promise<void> {
  await expect(canvas).toHaveAttribute(
    'data-render-profile',
    /^(hardware-enhanced|software-adaptive)$/,
  );
  await expect(canvas).toHaveAttribute('data-render-schedule', /^(continuous|on-demand)$/);
  await expect(canvas).toHaveAttribute('data-frame-state', 'rendered');
  const renderProfile = await canvas.getAttribute('data-render-profile');
  const expectedShadowQuality =
    renderProfile === 'software-adaptive'
      ? 'software-adaptive'
      : mode === 'fullscreen'
        ? 'high-with-ao'
        : 'adaptive';
  await expect(canvas).toHaveAttribute('data-shadow-quality', expectedShadowQuality);
}

async function captureStep15(page: Page, name: string): Promise<void> {
  await expectNoViewportOverflow(page);
  await expectRenderedImagesReady(page);
  await page.screenshot({
    path: `docs/qa/step-15/${name}.png`,
    animations: 'disabled',
  });
}

async function selectTool(page: Page, name: '创作桌面' | '平板电脑' | '作品纸箱'): Promise<void> {
  await page.getByRole('button', { name }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
}

test('boots into the complete Paperverse Landing surface', async ({ page }) => {
  await page.setViewportSize({ width: 1535, height: 982 });
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);

  await expect(page).toHaveTitle('Paperverse');
  await expect(page.getByRole('main', { name: 'Paperverse' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Paperverse' })).toBeVisible();
  await expect(page.getByText('一个让 AI 把想象折成现实的多模态创作工作室')).toBeVisible();
  await expect(page.locator('.landing__badges button')).toHaveCount(3);
  await expect
    .poll(() =>
      page.locator('.landing img').evaluateAll((images) =>
        images.every((image) => {
          const element = image as HTMLImageElement;
          return element.complete && element.naturalWidth > 0;
        }),
      ),
    )
    .toBe(true);
  await expectNoViewportOverflow(page);

  await page.screenshot({
    path: 'docs/qa/step-05/landing-1535x982.png',
    animations: 'disabled',
  });
});

test('plays with Landing stationery, box-contained paper models, and local confetti', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 982 });
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);

  const propImages = page.locator(
    '[data-landing-static="ruler"] .landing__prop-art, [data-landing-prop] .landing__prop-art',
  );
  await expect(propImages).toHaveCount(5);
  const initialBounds = await propImages.evaluateAll((elements) =>
    elements.map((element) => {
      const box = element.getBoundingClientRect();
      return { left: box.left, top: box.top, right: box.right, bottom: box.bottom };
    }),
  );
  for (const box of initialBounds) {
    expect(box.left).toBeGreaterThanOrEqual(-1);
    expect(box.top).toBeGreaterThanOrEqual(-1);
    expect(box.right).toBeLessThanOrEqual(1536);
    expect(box.bottom).toBeLessThanOrEqual(983);
  }

  expect(
    await page.locator('.landing__ribbon--green').evaluate((image) => ({
      width: (image as HTMLImageElement).naturalWidth,
      height: (image as HTMLImageElement).naturalHeight,
    })),
  ).toEqual({ width: 20, height: 53 });
  await expect(page.locator('.landing__showcase.cdk-drag')).toHaveCount(0);
  await expect(page.locator('[data-landing-static="ruler"].cdk-drag')).toHaveCount(0);
  await expect(page.locator('[data-landing-prop].cdk-drag')).toHaveCount(4);
  await expect(page.locator('[data-landing-paper].cdk-drag')).toHaveCount(2);

  const ruler = page.locator('[data-landing-static="ruler"]');
  const rulerBefore = (await ruler.boundingBox())!;
  await page.mouse.move(
    rulerBefore.x + rulerBefore.width / 2,
    rulerBefore.y + rulerBefore.height / 2,
  );
  await page.mouse.down();
  await page.mouse.move(rulerBefore.x + rulerBefore.width / 2 + 180, rulerBefore.y + 260, {
    steps: 8,
  });
  await page.mouse.up();
  const rulerAfter = (await ruler.boundingBox())!;
  expect(Math.abs(rulerAfter.x - rulerBefore.x)).toBeLessThanOrEqual(1);
  expect(Math.abs(rulerAfter.y - rulerBefore.y)).toBeLessThanOrEqual(1);

  expect(
    await page
      .locator('[data-landing-paper] img')
      .evaluateAll((images) =>
        images.every((image) => getComputedStyle(image).mixBlendMode === 'normal'),
      ),
  ).toBe(true);

  const scissors = page.locator('[data-landing-prop="scissors"]');
  const scissorsBefore = (await scissors.boundingBox())!;
  const artBefore = (await scissors.locator('.landing__prop-art').boundingBox())!;
  await scissors.hover();
  await expect
    .poll(async () => (await scissors.locator('.landing__prop-art').boundingBox())!.width)
    .toBeGreaterThan(artBefore.width);
  await page.mouse.move(
    scissorsBefore.x + scissorsBefore.width / 2,
    scissorsBefore.y + scissorsBefore.height / 2,
  );
  await page.mouse.down();
  await page.mouse.move(scissorsBefore.x + scissorsBefore.width / 2 + 170, 300, { steps: 10 });
  await page.mouse.up();
  const scissorsMoved = (await scissors.boundingBox())!;
  expect(scissorsMoved.x).toBeGreaterThan(scissorsBefore.x + 100);

  const paperBox = page.locator('.landing__showcase');
  const banana = page.locator('[data-landing-paper="banana"]');
  const paperBoxBounds = (await paperBox.boundingBox())!;
  const bananaBounds = (await banana.boundingBox())!;
  await page.mouse.move(
    bananaBounds.x + bananaBounds.width / 2,
    bananaBounds.y + bananaBounds.height / 2,
  );
  await page.mouse.down();
  await page.mouse.move(paperBoxBounds.x + paperBoxBounds.width + 300, paperBoxBounds.y + 600, {
    steps: 10,
  });
  await page.mouse.up();
  const constrainedBanana = (await banana.boundingBox())!;
  expect(constrainedBanana.x + constrainedBanana.width).toBeLessThanOrEqual(
    paperBoxBounds.x + paperBoxBounds.width + 1,
  );
  expect(constrainedBanana.y + constrainedBanana.height).toBeLessThanOrEqual(
    paperBoxBounds.y + paperBoxBounds.height + 1,
  );

  await page.getByRole('button', { name: 'DGX Spark' }).click();
  await expect(page.locator('.landing__confetti')).toHaveCount(28);
  await page.waitForTimeout(160);
  await page.screenshot({ path: 'docs/qa/review-02/landing-interactions-1535x982.png' });

  await page.reload();
  await page.evaluate(() => document.fonts.ready);
  const scissorsReset = (await page.locator('[data-landing-prop="scissors"]').boundingBox())!;
  expect(Math.abs(scissorsReset.x - scissorsBefore.x)).toBeLessThanOrEqual(1);
  expect(Math.abs(scissorsReset.y - scissorsBefore.y)).toBeLessThanOrEqual(1);

  await page.setViewportSize({ width: 1366, height: 768 });
  const compactBounds = await page
    .locator(
      '[data-landing-static="ruler"] .landing__prop-art, [data-landing-prop] .landing__prop-art',
    )
    .evaluateAll((elements) =>
      elements.map((element) => {
        const box = element.getBoundingClientRect();
        return { left: box.left, top: box.top, right: box.right, bottom: box.bottom };
      }),
    );
  for (const box of compactBounds) {
    expect(box.left).toBeGreaterThanOrEqual(-1);
    expect(box.top).toBeGreaterThanOrEqual(-1);
    expect(box.right).toBeLessThanOrEqual(1367);
    expect(box.bottom).toBeLessThanOrEqual(769);
  }
});

test('enters the true empty state with fixed shell geometry', async ({ page }) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openEmptyWorkspace(page);

  await expect(page.getByText('暂无创作记录')).toBeVisible();
  await expect(page.locator('.sidebar__record')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '创作桌面' })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await expect(page.getByRole('button', { name: '发送消息' })).toBeDisabled();

  const geometry = await page.evaluate(() => {
    const value = (selector: string) => {
      const box = document.querySelector(selector)!.getBoundingClientRect();
      return {
        x: Math.round(box.x),
        y: Math.round(box.y),
        width: Math.round(box.width),
        height: Math.round(box.height),
      };
    };
    return {
      sidebar: value('.app-shell__sidebar'),
      toolbar: value('.app-shell__toolbar'),
      workspace: value('.app-shell__workspace'),
      chat: value('pv-chat-panel'),
    };
  });
  expect(geometry.sidebar).toMatchObject({ x: 35, y: 32, width: 254, height: 928 });
  expect(geometry.toolbar).toMatchObject({ x: 321, y: 32, width: 703, height: 98 });
  expect(geometry.workspace).toMatchObject({ x: 321, y: 161, width: 703, height: 799 });
  expect(geometry.chat).toMatchObject({ x: 1056, y: 262, width: 444, height: 698 });
  await expect(page.locator('.sidebar')).toHaveCSS('border-top-width', '2px');
  await expect(page.locator('.sidebar')).toHaveCSS('border-top-color', 'rgb(255, 255, 255)');
  await expect(page.locator('.tool-switcher')).toHaveCSS('border-top-width', '2px');
  await expect(page.locator('.tool-switcher')).toHaveCSS('border-top-color', 'rgb(255, 255, 255)');
  await expect(page.locator('.tool-switcher__visual--tablet img')).toHaveAttribute(
    'src',
    '/assets/images/shell/toolbar-tablet.svg',
  );
  await expectNoViewportOverflow(page);
  await expectShellRegionsDoNotOverlap(page);

  await page.screenshot({
    path: 'docs/qa/step-05/empty-1535x994.png',
    animations: 'disabled',
  });
});

test('keeps the desktop shell operable at the supported boundary viewports', async ({ page }) => {
  const viewports = [
    { width: 1366, height: 768 },
    { width: 1920, height: 1080 },
  ];

  for (const viewport of viewports) {
    await page.setViewportSize(viewport);
    await openEmptyWorkspace(page);
    await expectNoViewportOverflow(page);
    await expectShellRegionsDoNotOverlap(page);
    await expect(page.getByRole('button', { name: '上传图片' })).toBeVisible();
    await expect(page.getByRole('button', { name: '+ 新建项目' })).toBeVisible();
    await expect(page.getByRole('textbox', { name: '给 AI 创作助手发送消息' })).toBeVisible();

    await page.screenshot({
      path: `docs/qa/step-05/empty-${viewport.width}x${viewport.height}.png`,
      animations: 'disabled',
    });
  }
});

test('loads three sessions from every empty-state creation entry', async ({ page }) => {
  const entryNames = ['开始设计', '+ 新建项目', '帮我做一个苹果纸模'];

  for (const name of entryNames) {
    await openEmptyWorkspace(page);
    await page.getByRole('button', { name, exact: true }).click();
    await expect(page.locator('.sidebar__record')).toHaveCount(3);
    await expect(page.getByRole('heading', { name: '简单苹果纸模创作' })).toBeVisible();
  }
});

test('validates and previews local images, then analyzes one from the chat image button', async ({
  page,
}) => {
  await page.addInitScript(() => {
    const trackedWindow = window as typeof window & { __paperverseRevokedUrls: string[] };
    trackedWindow.__paperverseRevokedUrls = [];
    const originalRevoke = URL.revokeObjectURL.bind(URL);
    URL.revokeObjectURL = (url: string) => {
      trackedWindow.__paperverseRevokedUrls.push(url);
      originalRevoke(url);
    };
  });

  const remoteOrUploadRequests: string[] = [];
  page.on('request', (request) => {
    const url = request.url();
    if (
      request.method() !== 'GET' ||
      (!url.startsWith('http://127.0.0.1:') && !url.startsWith('blob:'))
    ) {
      remoteOrUploadRequests.push(`${request.method()} ${url}`);
    }
  });

  await openEmptyWorkspace(page);
  const input = page.locator('input[type="file"]');
  await input.setInputFiles({
    name: 'notes.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('x'),
  });
  await expect(page.getByRole('alert')).toContainText('PNG、JPEG、WebP 或 GIF');
  await expect(page.getByRole('dialog')).toHaveCount(0);

  await input.setInputFiles({
    name: 'apple-reference.png',
    mimeType: 'image/png',
    buffer: TINY_PNG,
  });
  const dialog = page.getByRole('dialog', { name: '参考图片预览' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole('img', { name: 'apple-reference.png' })).toBeVisible();
  await expect(page.getByRole('button', { name: '关闭参考图片预览' })).toBeFocused();
  await page.screenshot({
    path: 'docs/qa/step-05/upload-preview-1535x994.png',
    animations: 'disabled',
  });

  await page.getByRole('button', { name: '取消', exact: true }).click();
  await expect(dialog).toBeHidden();
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as typeof window & { __paperverseRevokedUrls: string[] }).__paperverseRevokedUrls
            .length,
      ),
    )
    .toBe(1);

  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  const fileChooserPromise = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: '添加参考图片' }).click();
  const fileChooser = await fileChooserPromise;
  await fileChooser.setFiles({
    name: 'apple-reference.png',
    mimeType: 'image/png',
    buffer: TINY_PNG,
  });
  await expect(dialog).toBeVisible();
  await page.getByRole('button', { name: '使用这张图片' }).click();
  await expect(page.locator('.sidebar__record')).toHaveCount(3);
  await expect(page.locator('.chat__conversation')).toContainText(
    '已添加参考图：apple-reference.png',
  );
  await expect(page.locator('.chat__conversation')).toContainText('参考图已读取');
  await expect(page.locator('.app-toast')).toContainText('参考图已添加');
  await page.screenshot({
    path: 'docs/qa/review-01/chat-image-analysis-1535x994.png',
    animations: 'disabled',
  });
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as typeof window & { __paperverseRevokedUrls: string[] }).__paperverseRevokedUrls
            .length,
      ),
    )
    .toBe(1);
  expect(remoteOrUploadRequests).toEqual([]);
});

test('searches and switches the complete project context, returning from another tool', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openEmptyWorkspace(page);
  await page.getByRole('button', { name: '开始设计', exact: true }).click();

  const workspace = page.locator('.active-workspace');
  await expect(workspace).toHaveAttribute('data-session-id', 'session-apple-active');
  await expect(workspace).toHaveAttribute('data-agent-task-count', '7');
  await expect(page.locator('[data-note-kind="goal"]')).toContainText('苹果');
  await expect(page.locator('.chat__conversation')).toContainText('苹果造型');
  await expect(page.locator('[data-proposal-id="proposal-apple-b"]')).toHaveClass(/selected/);
  await expect(page.locator('.proposal').first()).toHaveCSS('border-top-width', '0px');
  await expect(page.locator('.tool-switcher__count')).toContainText('+1');
  const proposalLayout = await page.locator('.proposal').evaluateAll((proposals) =>
    proposals.map((proposal) => {
      const body = proposal.querySelector('.proposal__body')!.getBoundingClientRect();
      const risk = proposal
        .querySelector('.proposal__metrics > div:last-child')!
        .getBoundingClientRect();
      const image = proposal.querySelector('img') as HTMLImageElement;
      return {
        imageLoaded: image.complete && image.naturalWidth > 0,
        riskFitsBody: risk.bottom <= body.bottom + 1,
        riskHasHeight: risk.height >= 40,
      };
    }),
  );
  expect(proposalLayout).toEqual([
    { imageLoaded: true, riskFitsBody: true, riskHasHeight: true },
    { imageLoaded: true, riskFitsBody: true, riskHasHeight: true },
  ]);
  await page.screenshot({
    path: 'docs/qa/step-06/apple-session-1535x994.png',
    animations: 'disabled',
  });

  const search = page.getByRole('searchbox', { name: '搜索创作记录' });
  await search.fill('仓鼠');
  await expect(page.locator('.sidebar__record')).toHaveCount(1);
  await page.getByRole('button', { name: '仓鼠纸模制作，制作中' }).click();

  await expect(workspace).toHaveAttribute('data-session-id', 'session-hamster-keepsake');
  await expect(workspace).toHaveAttribute('data-agent-task-count', '4');
  await expect(page.locator('[data-note-kind="goal"]')).toContainText('仓鼠');
  await expect(page.locator('.chat__conversation')).toContainText('圆滚滚的仓鼠');
  await expect(page.getByRole('button', { name: '仓鼠纸模制作，制作中' })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await expect(page.locator('.tool-switcher__count')).toContainText('+1');
  await page.screenshot({
    path: 'docs/qa/step-06/hamster-session-1535x994.png',
    animations: 'disabled',
  });

  await search.fill('');
  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.getByRole('region', { name: '平板电脑' })).toBeVisible();
  await page.getByRole('button', { name: '几何纸模小屋，待确认' }).click();

  await expect(page.getByRole('button', { name: '创作桌面' })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await expect(workspace).toHaveAttribute('data-session-id', 'session-paper-house');
  await expect(workspace).toHaveAttribute('data-agent-task-count', '3');
  await expect(page.locator('[data-note-kind="goal"]')).toContainText('小屋');
  await expect(page.locator('.chat__conversation')).toContainText('屋顶');
  await expect(page.locator('[data-proposal-id="proposal-house-a"]')).toBeVisible();
});

test('creates a newest-first blank conversation without clearing user-level state', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await openEmptyWorkspace(page);
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await expect(page.locator('.sidebar__record')).toHaveCount(3);
  await expect(page.locator('.tool-switcher__count')).toContainText('+1');

  await page.getByRole('button', { name: '新建项目' }).click();
  await expect(page.locator('.sidebar__record')).toHaveCount(4);
  await expect(page.locator('.sidebar__record').first()).toContainText('未命名纸模');
  await expect(page.locator('.sidebar__record').first()).toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.active-workspace')).toHaveCount(0);
  await expect(page.locator('.empty-workspace')).toHaveAttribute('data-empty-mode', 'project');
  await expect(page.getByRole('heading', { name: '开始这个纸模项目' })).toBeVisible();
  await expect(page.getByRole('button', { name: '开始描述项目' })).toBeVisible();
  await expect(page.locator('.chat__conversation')).toContainText('想把什么想法折成纸模');
  await expect(page.locator('.tool-switcher__count')).toContainText('+1');
  await expectNoViewportOverflow(page);
  await expectShellRegionsDoNotOverlap(page);

  await page.screenshot({
    path: 'docs/qa/step-06/blank-session-1366x768.png',
    animations: 'disabled',
  });
});

test('streams chat before updating the matching sticky note and keeps the panel at latest', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const note = page.locator('[data-note-kind="simplification"]');
  const originalContent = await note.locator('p').textContent();
  const composer = page.getByRole('textbox', { name: '给 AI 创作助手发送消息' });
  await page.evaluate((expectedContent) => {
    const captureCausalState = (): boolean => {
      const isStreaming = Boolean(document.querySelector('[data-message-status="streaming"]'));
      const content =
        document.querySelector('[data-note-kind="simplification"] p')?.textContent ?? '';
      if (isStreaming && content === expectedContent) {
        document.documentElement.dataset['chatCausalOrder'] = 'streaming-before-note';
        return true;
      }
      return false;
    };
    const observer = new MutationObserver(() => {
      if (captureCausalState()) {
        observer.disconnect();
      }
    });
    observer.observe(document.body, {
      attributes: true,
      characterData: true,
      childList: true,
      subtree: true,
    });
  }, originalContent ?? '');

  await composer.fill('叶片再简化一点');
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(page.locator('[data-message-status="thinking"]')).toBeVisible();
  await expect(page.getByRole('button', { name: '发送消息' })).toBeDisabled();
  await expect(page.locator('.chat__suggestions button').first()).toBeDisabled();
  await expect(note.locator('p')).toHaveText(originalContent ?? '');

  await expect(page.locator('html')).toHaveAttribute(
    'data-chat-causal-order',
    'streaming-before-note',
  );
  await expect(note.locator('p')).toContainText('叶片采用单片折叠结构');
  await expect(note).toHaveClass(/sticky-note--highlighted/);
  await expect(page.locator('.chat__conversation')).toHaveAttribute('aria-busy', 'false');
  await expect(page.locator('.chat__suggestions button').first()).toBeEnabled();

  await expect
    .poll(() =>
      page
        .locator('.chat__conversation')
        .evaluate((conversation) =>
          Math.round(
            conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight,
          ),
        ),
    )
    .toBeLessThanOrEqual(1);
  await page.screenshot({
    path: 'docs/qa/step-07/chat-note-update-1535x994.png',
    animations: 'disabled',
  });
});

test('persists manual note content and requires explicit apply or keep for AI updates', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  let goal = page.locator('[data-note-kind="goal"]');

  await expect(goal).toHaveCSS('border-top-color', 'rgba(0, 0, 0, 0)');
  await goal.locator('.sticky-note__content').click();
  await expect(goal).toHaveClass(/sticky-note--selected/);
  await expect(goal).toHaveCSS('border-top-color', 'rgb(243, 144, 188)');
  const summary = page.locator('[data-note-kind="summary"]');
  await summary.locator('.sticky-note__content').click();
  await expect(summary).toHaveClass(/sticky-note--selected/);
  await expect(goal).not.toHaveClass(/sticky-note--selected/);
  await page.locator('.notes__grid').dispatchEvent('pointerdown');
  await expect(summary).not.toHaveClass(/sticky-note--selected/);

  await goal.locator('.sticky-note__content').dblclick();
  const editor = page.getByRole('textbox', { name: '编辑目标便利贴' });
  await expect(editor).toBeFocused();
  await editor.fill('我手动确认的苹果桌面摆件');
  await page.getByRole('heading', { name: '创作摘要' }).click();
  await expect(goal.locator('p')).toHaveText('我手动确认的苹果桌面摆件');
  await expect(goal).toHaveAttribute('data-note-source', 'user');

  await page.reload();
  await page.evaluate(() => document.fonts.ready);
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  goal = page.locator('[data-note-kind="goal"]');
  await expect(goal.locator('p')).toHaveText('我手动确认的苹果桌面摆件');

  const composer = page.getByRole('textbox', { name: '给 AI 创作助手发送消息' });
  await composer.fill('目标改成结构简洁的苹果桌面摆件');
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(goal.getByText('AI 有更新')).toBeVisible();
  await expect(goal.locator('p')).toHaveText('我手动确认的苹果桌面摆件');
  await page.screenshot({
    path: 'docs/qa/step-07/manual-note-suggestion-1535x994.png',
    animations: 'disabled',
  });

  await page.getByRole('button', { name: '保留 目标便利贴 的我的版本' }).click();
  await expect(goal.getByText('AI 有更新')).toHaveCount(0);
  await expect(goal.locator('p')).toHaveText('我手动确认的苹果桌面摆件');

  await composer.fill('目标继续作为苹果桌面摆件');
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(goal.getByText('AI 有更新')).toBeVisible();
  await page.getByRole('button', { name: '应用 目标便利贴 的 AI 更新' }).click();
  await expect(goal.locator('p')).toContainText('立体苹果纸模');
  await expect(goal.getByText('AI 有更新')).toHaveCount(0);
});

test('constrains dragged notes to the glass board and restores position and z-index', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const boundary = page.locator('.notes__grid');
  let goal = page.locator('[data-note-kind="goal"]');
  const boundaryBox = (await boundary.boundingBox())!;
  const initialBox = (await goal.boundingBox())!;

  await page.mouse.move(initialBox.x + initialBox.width / 2, initialBox.y + initialBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(
    boundaryBox.x + boundaryBox.width + 400,
    boundaryBox.y + boundaryBox.height + 300,
    {
      steps: 12,
    },
  );
  await page.mouse.up();

  const draggedBox = (await goal.boundingBox())!;
  expect(draggedBox.x + draggedBox.width).toBeLessThanOrEqual(
    boundaryBox.x + boundaryBox.width + 1,
  );
  expect(draggedBox.y + draggedBox.height).toBeLessThanOrEqual(
    boundaryBox.y + boundaryBox.height + 1,
  );
  expect(draggedBox.x).toBeGreaterThanOrEqual(boundaryBox.x - 1);
  expect(draggedBox.y).toBeGreaterThanOrEqual(boundaryBox.y - 1);

  const persisted = await page.evaluate(() => {
    const raw = localStorage.getItem('paperverse:v1:notes:session-apple-active');
    const envelope = JSON.parse(raw ?? '{}') as {
      payload?: { id: string; position: { x: number; y: number }; zIndex: number }[];
    };
    return envelope.payload?.find((note) => note.id === 'note-apple-goal') ?? null;
  });
  expect(persisted).not.toBeNull();
  expect(persisted!.zIndex).toBeGreaterThan(6);

  await page.reload();
  await page.evaluate(() => document.fonts.ready);
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  goal = page.locator('[data-note-kind="goal"]');
  const restoredBox = (await goal.boundingBox())!;
  expect(Math.abs(restoredBox.x - draggedBox.x)).toBeLessThanOrEqual(2);
  expect(Math.abs(restoredBox.y - draggedBox.y)).toBeLessThanOrEqual(2);
  expect(Number(await goal.evaluate((note) => getComputedStyle(note).zIndex))).toBe(
    persisted!.zIndex,
  );

  await page.screenshot({
    path: 'docs/qa/step-07/dragged-note-restored-1535x994.png',
    animations: 'disabled',
  });
});

test('adds, edits, deletes, undoes, and restores a user-owned custom note', async ({ page }) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);

  await page.getByRole('button', { name: '添加空白便利贴' }).click();
  let custom = page.locator('[data-note-kind="custom"]');
  await expect(custom).toHaveCount(1);
  const titleEditor = page.getByRole('textbox', { name: '编辑自定义便利贴标题' });
  await expect(titleEditor).toBeFocused();
  await titleEditor.fill('观察笔记');
  await page.getByRole('textbox', { name: '编辑自定义便利贴正文' }).fill('保留我的自由记录');
  await page.getByRole('heading', { name: '创作摘要' }).click();
  await expect(custom.getByRole('heading', { name: '观察笔记' })).toBeVisible();
  await expect(custom.locator('p')).toHaveText('保留我的自由记录');

  await custom.hover();
  await custom.getByRole('button', { name: '删除观察笔记' }).click();
  await expect(custom).toHaveCount(0);
  await expect(page.locator('.app-toast')).toContainText('已删除自定义便利贴');
  await page.getByRole('button', { name: '撤销' }).click();
  custom = page.locator('[data-note-kind="custom"]');
  await expect(custom.getByRole('heading', { name: '观察笔记' })).toBeVisible();

  await page.reload();
  await page.evaluate(() => document.fonts.ready);
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  custom = page.locator('[data-note-kind="custom"]');
  await expect(custom.getByRole('heading', { name: '观察笔记' })).toBeVisible();
  await expect(custom.locator('p')).toHaveText('保留我的自由记录');
});

test('opens proposal preview in sync mode and links preset 3D and 2D hotspots', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const proposal = page.locator('[data-proposal-id="proposal-apple-b"]');
  const openButton = proposal.getByRole('button', { name: '选择方案 B' });

  await openButton.click();
  const dialog = page.getByRole('dialog', { name: '方案 B 预览与结构确认' });
  await expect(dialog).toBeVisible();
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute('data-viewer-mode', 'sync');
  await expect(proposal).not.toHaveClass(/proposal--final/);
  await expect(dialog.getByRole('radio', { name: '同步模式' })).toHaveAttribute(
    'aria-checked',
    'true',
  );

  await dialog.getByRole('button', { name: '在 2D 图纸中选择叶片' }).click();
  await expect(dialog.getByRole('button', { name: '在 3D 模型中选择叶片' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await expect(dialog.locator('.linked-preview__part-label').last()).toContainText('叶片');

  const modelSurface = dialog.locator('[data-model-drag-surface]');
  const modelBox = (await modelSurface.boundingBox())!;
  await page.mouse.move(modelBox.x + modelBox.width / 2, modelBox.y + modelBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(modelBox.x + modelBox.width, modelBox.y, { steps: 6 });
  await page.mouse.up();
  const modelTransform = await dialog
    .locator('.linked-preview__canvas--model img')
    .evaluate((image) => (image as HTMLElement).style.transform);
  const rotationValues = [...modelTransform.matchAll(/rotate[XY]\((-?\d+(?:\.\d+)?)deg\)/g)].map(
    (match) => Math.abs(Number(match[1])),
  );
  expect(rotationValues).toHaveLength(2);
  expect(Math.max(...rotationValues)).toBeLessThanOrEqual(2.16);

  await page.screenshot({
    path: 'docs/qa/step-08/proposal-sync-1535x994.png',
    animations: 'disabled',
  });

  await dialog.getByRole('radio', { name: '信息模式' }).click();
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute('data-viewer-mode', 'info');
  await expect(dialog.locator('.artifact-info__details h2')).toContainText('方案 B');
  await dialog.getByRole('radio', { name: '2D 图纸' }).click();
  await expect(dialog.locator('.artifact-info__preview-canvas img')).toHaveAttribute(
    'src',
    /paperverse-apple-blueprint\.png/,
  );
  await dialog.getByRole('button', { name: '确认此方案' }).focus();
  await page.mouse.move(760, 140);
  await expect(page.locator('.pv-tooltip')).toHaveCount(0);
  await page.screenshot({
    path: 'docs/qa/step-08/proposal-info-1535x994.png',
    animations: 'disabled',
  });

  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(openButton).toBeFocused();
});

test('keeps proposal confirmation explicit and advances the workflow after confirmation', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const proposalB = page.locator('[data-proposal-id="proposal-apple-b"]');

  await proposalB.getByRole('button', { name: '选择方案 B' }).click();
  let dialog = page.getByRole('dialog', { name: '方案 B 预览与结构确认' });
  await dialog.getByRole('button', { name: '继续优化' }).click();
  await expect(dialog).toBeHidden();
  const composer = page.getByRole('textbox', { name: '给 AI 创作助手发送消息' });
  await expect(composer).toBeFocused();
  await expect(composer).toHaveValue('继续优化方案 B：');
  await expect(proposalB).not.toHaveClass(/proposal--final/);
  await composer.fill('');

  await proposalB.getByRole('button', { name: '选择方案 B' }).click();
  dialog = page.getByRole('dialog', { name: '方案 B 预览与结构确认' });
  await dialog.getByRole('button', { name: '确认此方案' }).click();
  await expect(dialog).toBeHidden();
  await expect(page.locator('.mascot__character')).toHaveAttribute('data-motion', 'cheer');
  await expect(page.locator('.active-workspace')).toHaveAttribute('data-session-stage', 'unfold');
  await expect(proposalB).toHaveClass(/proposal--final/);
  await expect(proposalB.getByRole('button', { name: '已确认方案 B' })).toBeVisible();
  await expect(page.locator('.chat__conversation')).toContainText('Structure 已完成');
  await expect(page.locator('.chat__conversation')).toContainText('Unfold Agent 正在生成展开图');
  await expect(page.locator('[aria-label="有新的工坊状态"]')).toBeVisible();
  await expect(page.getByRole('button', { name: '创作桌面' })).toHaveAttribute(
    'aria-current',
    'page',
  );

  await page.screenshot({
    path: 'docs/qa/step-08/proposal-confirmed-1535x994.png',
    animations: 'disabled',
  });

  const proposalA = page.locator('[data-proposal-id="proposal-apple-a"]');
  await proposalA.getByRole('button', { name: '选择方案 A' }).click();
  dialog = page.getByRole('dialog', { name: '方案 A 预览与结构确认' });
  await dialog.getByRole('button', { name: '确认此方案' }).click();
  await expect(dialog).toBeHidden();
  await expect(proposalA).toHaveClass(/proposal--final/);
  await expect(proposalB).not.toHaveClass(/proposal--final/);
  await expect(proposalA.getByRole('button', { name: '已确认方案 A' })).toBeVisible();
});

test('opens the anchored user menu and restores focus on keyboard or outside dismissal', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const trigger = page.getByRole('button', { name: '打开用户菜单' });

  await trigger.click();
  const menu = page.getByRole('menu', { name: '用户菜单' });
  await expect(menu).toBeVisible();
  await expect(menu.getByRole('menuitem', { name: /个人中心/ })).toBeFocused();
  await expect(page.getByRole('button', { name: '关闭用户菜单' })).toHaveAttribute(
    'aria-expanded',
    'true',
  );
  await page.screenshot({
    path: 'docs/qa/step-09/user-dropdown-1535x994.png',
    animations: 'disabled',
  });

  await page.keyboard.press('Escape');
  await expect(menu).toBeHidden();
  await expect(trigger).toBeFocused();

  await trigger.click();
  await expect(menu).toBeVisible();
  const desktopButton = page.getByRole('button', { name: '创作桌面' });
  await desktopButton.click();
  await expect(menu).toBeHidden();
  await expect(desktopButton).toBeFocused();
});

test('renders the profile as read-only and uses the shared mock feedback channel', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const trigger = page.getByRole('button', { name: '打开用户菜单' });
  await trigger.click();
  await page.getByRole('menuitem', { name: /个人中心/ }).click();

  const dialog = page.getByRole('dialog', { name: '个人中心' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole('heading', { name: '个人中心 Profile' })).toBeVisible();
  await expect(dialog.getByRole('textbox', { name: '用户名' })).toHaveValue('fiberball');
  await expect(dialog.getByRole('textbox', { name: '用户名' })).toHaveAttribute('readonly', '');
  await expect(dialog.getByRole('textbox', { name: '邮箱地址' })).toHaveValue(
    'fiberball@paperverse.com',
  );
  await expect(dialog.getByLabel('作品统计')).toContainText('4');

  await dialog.getByRole('button', { name: '编辑资料' }).click();
  await expect(page.getByRole('status')).toContainText('账户服务接入后开放');
  await page.screenshot({
    path: 'docs/qa/step-09/profile-modal-1535x994.png',
    animations: 'disabled',
  });

  await dialog.getByRole('button', { name: '关闭个人中心' }).click();
  await expect(dialog).toBeHidden();
  await expect(trigger).toBeFocused();
});

test('discards settings drafts, persists saved values, and keeps local data across logout', async ({
  page,
}) => {
  test.slow();
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  let trigger = page.getByRole('button', { name: '打开用户菜单' });

  await trigger.click();
  await page.getByRole('menuitem', { name: /设置/ }).click();
  let dialog = page.getByRole('dialog', { name: '设置' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByLabel(/语言设置/)).toHaveValue('zh-CN');
  await expect(dialog.getByRole('radio', { name: '浅色 Light' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('switch', { name: '邮件通知' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('button', { name: /保存更改/ })).toBeDisabled();

  await dialog.getByRole('radio', { name: '深色 Dark' }).click();
  await dialog.getByRole('switch', { name: '邮件通知' }).click();
  await expect(dialog.getByRole('button', { name: /保存更改/ })).toBeEnabled();
  await dialog.getByRole('button', { name: /修改密码/ }).click();
  await expect(page.getByRole('status')).toContainText('账户服务接入后开放');
  await page.screenshot({
    path: 'docs/qa/step-09/settings-modal-1535x994.png',
    animations: 'disabled',
  });
  await dialog.getByRole('button', { name: /取消/ }).click();
  await expect(dialog).toBeHidden();

  await trigger.click();
  await page.getByRole('menuitem', { name: /设置/ }).click();
  dialog = page.getByRole('dialog', { name: '设置' });
  await expect(dialog.getByRole('radio', { name: '浅色 Light' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('switch', { name: '邮件通知' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await dialog.getByLabel(/语言设置/).selectOption('en-US');
  await dialog.getByRole('radio', { name: '深色 Dark' }).click();
  await dialog.getByRole('switch', { name: '邮件通知' }).click();
  await dialog.getByRole('switch', { name: '系统通知' }).click();
  await dialog.getByRole('button', { name: /保存更改/ }).click();
  await expect(dialog).toBeHidden();
  await expect(page.getByRole('status')).toContainText('设置已保存');

  const savedSettings = await page.evaluate(() => {
    const raw = localStorage.getItem('paperverse:v1:settings');
    return raw ? JSON.parse(raw) : null;
  });
  expect(savedSettings.payload).toMatchObject({
    language: 'en-US',
    theme: 'dark',
    emailNotifications: false,
    systemNotifications: false,
  });

  const goal = page.locator('[data-note-kind="goal"]');
  await goal.locator('.sticky-note__content').dblclick();
  await page.getByRole('textbox', { name: '编辑目标便利贴' }).fill('退出后仍保留的苹果目标');
  await page.getByRole('heading', { name: '创作摘要' }).click();
  await expect(goal.locator('p')).toHaveText('退出后仍保留的苹果目标');

  trigger = page.getByRole('button', { name: '打开用户菜单' });
  await trigger.click();
  await page.getByRole('menuitem', { name: /退出登录/ }).click();
  await expect(page.getByRole('main', { name: 'Paperverse' })).toBeVisible();

  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.getByText('暂无创作记录')).toBeVisible();
  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await expect(page.locator('[data-note-kind="goal"] p')).toHaveText('退出后仍保留的苹果目标');

  trigger = page.getByRole('button', { name: '打开用户菜单' });
  await trigger.click();
  await page.getByRole('menuitem', { name: /设置/ }).click();
  dialog = page.getByRole('dialog', { name: '设置' });
  await expect(dialog.getByLabel(/语言设置/)).toHaveValue('en-US');
  await expect(dialog.getByRole('radio', { name: '深色 Dark' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('switch', { name: '系统通知' })).toHaveAttribute(
    'aria-checked',
    'false',
  );
  await dialog.getByRole('button', { name: /取消/ }).click();

  await page.getByRole('button', { name: '语音输入' }).click();
  await expect(page.getByRole('status')).toContainText('语音输入将在识别服务接入后开放');
});

test('serializes large tool objects and clears notifications on first actual view', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const stage = page.locator('.tool-stage');
  const galleryButton = page.getByRole('button', { name: '作品纸箱' });
  const tabletButton = page.getByRole('button', { name: '平板电脑' });
  const desktopButton = page.getByRole('button', { name: '创作桌面' });
  await page.evaluate(() => {
    const tracked = window as typeof window & {
      __paperverseToolTransitions?: {
        phase: string | null;
        visible: string | null;
        pending: string | null;
      }[];
    };
    const stage = document.querySelector('.tool-stage')!;
    tracked.__paperverseToolTransitions = [];
    const record = () => {
      tracked.__paperverseToolTransitions!.push({
        phase: stage.getAttribute('data-tool-phase'),
        visible: stage.getAttribute('data-visible-tool'),
        pending: stage.getAttribute('data-pending-tool'),
      });
    };
    new MutationObserver(record).observe(stage, {
      attributes: true,
      attributeFilter: ['data-tool-phase', 'data-visible-tool', 'data-pending-tool'],
    });
    record();
  });
  const resetTransitions = () =>
    page.evaluate(() => {
      (
        window as typeof window & { __paperverseToolTransitions?: unknown[] }
      ).__paperverseToolTransitions = [];
    });
  const readTransitions = () =>
    page.evaluate(
      () =>
        (
          window as typeof window & {
            __paperverseToolTransitions?: {
              phase: string | null;
              visible: string | null;
              pending: string | null;
            }[];
          }
        ).__paperverseToolTransitions ?? [],
    );

  const shellBefore = await page.evaluate(() => {
    const selectors = [
      '.app-shell__sidebar',
      '.app-shell__toolbar',
      'pv-chat-panel',
      'pv-mascot-guide',
    ];
    return selectors.map((selector) => {
      const box = document.querySelector(selector)!.getBoundingClientRect();
      return [box.x, box.y, box.width, box.height].map(Math.round);
    });
  });

  await expect(page.locator('.tool-switcher__count')).toContainText('+1');
  await resetTransitions();
  await galleryButton.click();
  await expect(stage).toHaveAttribute('data-visible-tool', 'gallery');
  await expect(page.locator('.tool-switcher__count')).toHaveCount(0);
  await expect(page.locator('pv-gallery-collection')).toHaveCount(1);
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  expect(await readTransitions()).toContainEqual(
    expect.objectContaining({ phase: 'entering', visible: 'gallery' }),
  );

  const shellDuring = await page.evaluate(() => {
    const selectors = [
      '.app-shell__sidebar',
      '.app-shell__toolbar',
      'pv-chat-panel',
      'pv-mascot-guide',
    ];
    return selectors.map((selector) => {
      const box = document.querySelector(selector)!.getBoundingClientRect();
      return [box.x, box.y, box.width, box.height].map(Math.round);
    });
  });
  expect(shellDuring).toEqual(shellBefore);
  await page.screenshot({
    path: 'docs/qa/step-10/gallery-settled-1535x994.png',
    animations: 'disabled',
  });

  await resetTransitions();
  await desktopButton.click();
  await expect(stage).toHaveAttribute('data-visible-tool', 'desktop');
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  expect(await readTransitions()).toContainEqual(
    expect.objectContaining({ phase: 'exiting', visible: 'gallery', pending: 'desktop' }),
  );

  await page
    .locator('[data-proposal-id="proposal-apple-b"]')
    .getByRole('button', { name: '选择方案 B' })
    .click();
  await page
    .getByRole('dialog', { name: '方案 B 预览与结构确认' })
    .getByRole('button', { name: '确认此方案' })
    .click();
  await expect(page.locator('[aria-label="有新的工坊状态"]')).toBeVisible();

  await resetTransitions();
  await tabletButton.click();
  await expect(stage).toHaveAttribute('data-visible-tool', 'tablet');
  await expect(page.locator('[aria-label="有新的工坊状态"]')).toHaveCount(0);
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  expect(await readTransitions()).toContainEqual(
    expect.objectContaining({ phase: 'entering', visible: 'tablet' }),
  );

  await resetTransitions();
  await galleryButton.click();
  await expect(stage).toHaveAttribute('data-visible-tool', 'gallery');
  await expect(page.locator('pv-gallery-collection')).toHaveCount(1);
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  const tabletToGallery = await readTransitions();
  expect(tabletToGallery).toContainEqual(
    expect.objectContaining({ phase: 'exiting', visible: 'tablet', pending: 'gallery' }),
  );
  expect(tabletToGallery).toContainEqual(
    expect.objectContaining({ phase: 'entering', visible: 'gallery' }),
  );
});

test('coalesces rapid toolbar clicks to the final requested tool', async ({ page }) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const stage = page.locator('.tool-stage');

  await page.getByRole('button', { name: '作品纸箱' }).click();
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');

  await page.evaluate(() => {
    const buttons = document.querySelectorAll<HTMLButtonElement>('pv-tool-switcher button');
    buttons[1].click();
    buttons[0].click();
    buttons[2].click();
    buttons[1].click();
  });
  await expect(stage).toHaveAttribute('data-visible-tool', 'gallery');
  await expect(stage).toHaveAttribute('data-tool-phase', 'exiting');
  await expect(stage).toHaveAttribute('data-pending-tool', 'tablet');
  await expect(page.locator('pv-gallery-collection')).toHaveCount(1);

  await expect(stage).toHaveAttribute('data-visible-tool', 'tablet');
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  await expect(page.locator('pv-workshop-status')).toHaveCount(1);
  await expect(page.locator('pv-gallery-collection')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '平板电脑' })).toHaveAttribute(
    'aria-current',
    'page',
  );
});

test('renders the embedded iPad from the active session Agent task data', async ({ page }) => {
  let releaseWorkshopModel!: () => void;
  const workshopModelGate = new Promise<void>((resolve) => {
    releaseWorkshopModel = resolve;
  });
  await page.route('**/workshop-with-furnitures.glb', async (route) => {
    await workshopModelGate;
    await route.continue();
  });
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');

  const workshop = page.getByRole('region', { name: '平板电脑 Agent 工坊状态' });
  const scenePreview = workshop.getByRole('group', { name: 'Paperverse 3D Agent 工坊预览' });
  await expect(scenePreview.locator('.workshop-3d__spinner')).toBeVisible();
  await expect(scenePreview).toContainText('正在搭建 3D 工坊…');
  await expect(scenePreview.locator('img')).toHaveCount(0);
  releaseWorkshopModel();

  await expect(workshop).toBeVisible();
  await expect(workshop.getByRole('heading', { name: /工坊状态/ })).toBeVisible();
  await expect(workshop.getByText('结构分析中')).toBeVisible();
  await expect(workshop.locator('[data-agent-id]')).toHaveCount(7);
  await expect(workshop.locator('[data-agent-id="agent-intent"]')).toHaveAttribute(
    'data-agent-status',
    'complete',
  );
  const structure = workshop.locator('[data-agent-id="agent-structure"]');
  await expect(structure).toHaveAttribute('data-agent-status', 'working');
  await expect(structure.getByRole('progressbar', { name: '结构生成 Agent进度' })).toHaveAttribute(
    'aria-valuenow',
    '58',
  );
  const workingAnimation = await structure
    .locator('.agent-task__status i')
    .evaluate((dot) => getComputedStyle(dot).animationName);
  expect(workingAnimation).not.toBe('none');
  await page.waitForTimeout(420);
  await expect(structure.getByRole('progressbar', { name: '结构生成 Agent进度' })).toHaveAttribute(
    'aria-valuenow',
    '58',
  );
  await expect(scenePreview).toHaveAttribute('data-render-state', 'ready');
  await expect(scenePreview).toHaveAttribute('data-visual-style', 'arctic-dark');
  const embeddedCanvas = scenePreview.locator('canvas.workshop-3d__canvas');
  await expect(embeddedCanvas).toBeVisible();
  await expectWorkshopRenderProfile(embeddedCanvas, 'embedded');
  await expect(scenePreview.locator('[data-scene-agent-control]')).toHaveCount(7);

  await page.screenshot({
    path: 'docs/qa/step-11/tablet-status-before-confirm-1535x994.png',
    animations: 'disabled',
  });

  await structure.click();
  const focusedDialog = page.getByRole('dialog', {
    name: '简单苹果纸模创作 Agent 工坊全景',
  });
  await expect(focusedDialog.locator('.agent-record')).toContainText('结构生成 Agent');
  await expect(focusedDialog.locator('.agent-record')).toContainText('3D 制作类 Agent');
  await expect(focusedDialog.locator('[data-scene-agent-label="agent-structure"]')).toHaveClass(
    /pv-workshop-agent-label--selected/,
  );
  await focusedDialog.getByRole('button', { name: '关闭全屏 Agent 工坊' }).click();
  await expect(structure).toBeFocused();

  await page.getByRole('button', { name: '仓鼠纸模制作，制作中' }).click();
  await expect(page.locator('.active-workspace')).toHaveAttribute(
    'data-session-id',
    'session-hamster-keepsake',
  );
  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await expect(workshop.locator('[data-agent-id]')).toHaveCount(4);
  await expect(workshop).toContainText('需求整理 Agent');
  await expect(workshop).toContainText('试装检查 Agent');
});

test('reflects proposal workflow changes in the iPad and opens the scene overlay', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  await page
    .locator('[data-proposal-id="proposal-apple-b"]')
    .getByRole('button', { name: '选择方案 B' })
    .click();
  await page
    .getByRole('dialog', { name: '方案 B 预览与结构确认' })
    .getByRole('button', { name: '确认此方案' })
    .click();
  await expect(page.locator('[aria-label="有新的工坊状态"]')).toBeVisible();

  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  const workshop = page.getByRole('region', { name: '平板电脑 Agent 工坊状态' });
  await expect(page.locator('[aria-label="有新的工坊状态"]')).toHaveCount(0);
  await expect(workshop.getByText('展开图生成中')).toBeVisible();
  await expect(workshop.locator('[data-agent-id="agent-structure"]')).toHaveAttribute(
    'data-agent-status',
    'complete',
  );
  await expect(
    workshop
      .locator('[data-agent-id="agent-structure"]')
      .getByRole('progressbar', { name: '结构生成 Agent进度' }),
  ).toHaveAttribute('aria-valuenow', '100');
  await expect(workshop.locator('[data-agent-id="agent-unfold"]')).toHaveAttribute(
    'data-agent-status',
    'working',
  );
  await expect(
    workshop
      .locator('[data-agent-id="agent-unfold"]')
      .getByRole('progressbar', { name: '展开计算 Agent进度' }),
  ).toHaveAttribute('aria-valuenow', '24');

  await page.screenshot({
    path: 'docs/qa/step-11/tablet-status-after-confirm-1535x994.png',
    animations: 'disabled',
  });

  const fullscreenButton = workshop.getByRole('button', { name: '全屏查看 Agent 工坊' });
  await fullscreenButton.click();
  const dialog = page.getByRole('dialog', { name: '简单苹果纸模创作 Agent 工坊全景' });
  await expect(dialog).toBeVisible();
  const sceneView = dialog.getByRole('group', {
    name: '可交互的 Paperverse 3D Agent 工坊全景',
  });
  await expect(sceneView).toHaveAttribute('data-render-state', 'ready');
  await expect(sceneView).toHaveAttribute('data-visual-style', 'arctic-dark');
  const fullscreenCanvas = sceneView.locator('canvas.workshop-3d__canvas');
  await expect(fullscreenCanvas).toBeVisible();
  await expectWorkshopRenderProfile(fullscreenCanvas, 'fullscreen');
  await expect(dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' })).toBeFocused();
  await dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' }).click();
  await expect(dialog).toBeHidden();
  await expect(fullscreenButton).toBeFocused();
});

test('renders the full-screen workshop from scene coordinates and workflow state', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  const workshop = page.getByRole('region', { name: '平板电脑 Agent 工坊状态' });
  const fullscreenButton = workshop.getByRole('button', { name: '全屏查看 Agent 工坊' });
  await fullscreenButton.click();

  let dialog = page.getByRole('dialog', { name: '简单苹果纸模创作 Agent 工坊全景' });
  let scene = dialog.locator('.workshop-scene');
  await expect(scene).toHaveAttribute('data-session-id', 'session-apple-active');
  await expect(scene).toHaveAttribute('data-workflow-stage', 'structure');
  const sceneView = scene.getByRole('group', {
    name: '可交互的 Paperverse 3D Agent 工坊全景',
  });
  await expect(sceneView).toHaveAttribute('data-render-state', 'ready');
  await expect(sceneView).toHaveAttribute('data-visual-style', 'arctic-dark');
  await expectWorkshopRenderProfile(sceneView.locator('canvas.workshop-3d__canvas'), 'fullscreen');
  await expect(scene.locator('[data-scene-agent-control]')).toHaveCount(7);
  const structureAgent = scene.locator('[data-scene-agent-control="agent-structure"]');
  await expect(structureAgent).toHaveAttribute('data-agent-status', 'working');
  await expect(structureAgent).toHaveAttribute('data-agent-category', 'making');
  await expect(scene.locator('[data-workflow-step="intent"]')).toHaveAttribute(
    'data-workflow-state',
    'complete',
  );
  await expect(scene.locator('[data-workflow-step="structure"]')).toHaveAttribute(
    'data-workflow-state',
    'active',
  );
  await expect(scene.locator('[data-workflow-step="unfold"]')).toHaveAttribute(
    'data-workflow-state',
    'pending',
  );
  await expect(sceneView.locator('.workshop-3d__loading')).toHaveCount(0);
  await expect(sceneView.locator('img')).toHaveCount(0);
  const structureLabel = scene.locator('[data-scene-agent-label="agent-structure"]');
  await structureLabel.hover();
  await expect(structureLabel).toHaveClass(/pv-workshop-agent-label--expanded/);
  await expect(structureLabel).toContainText('能力 制作 · 检查 · 装配');
  await structureAgent.focus();
  await structureAgent.press('Enter');
  const record = scene.locator('.agent-record');
  await expect(record).toBeVisible();
  await expect(record).toContainText('结构生成 Agent');
  await expect(record).toContainText('3D 制作类 Agent');
  await expect(record.locator('[data-record-status="running"]')).toBeVisible();
  const closeRecord = record.getByRole('button', { name: '关闭 Agent 工作记录' });
  await expect(closeRecord).toBeFocused();
  await page.waitForTimeout(500);
  await page.screenshot({
    path: 'docs/qa/step-12/workshop-agent-record-1535x994.png',
    animations: 'disabled',
  });
  await closeRecord.click();
  await expect(structureAgent).toBeFocused();
  const resetView = dialog.getByRole('button', { name: '重置 3D 工坊视角' });
  await resetView.click();
  await expect(resetView).toBeFocused();
  const dialogBox = await dialog.boundingBox();
  expect(dialogBox).not.toBeNull();
  expect(dialogBox!.width).toBeLessThanOrEqual(1301);
  expect(dialogBox!.height).toBeLessThanOrEqual(901);
  await expectWorkshopSceneAligned(dialog);
  await page.screenshot({
    path: 'docs/qa/step-12/workshop-scene-before-confirm-1535x994.png',
    animations: 'disabled',
  });

  await dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' }).click();
  await expect(fullscreenButton).toBeFocused();
  await page.getByRole('button', { name: '创作桌面' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await page
    .locator('[data-proposal-id="proposal-apple-b"]')
    .getByRole('button', { name: '选择方案 B' })
    .click();
  await page
    .getByRole('dialog', { name: '方案 B 预览与结构确认' })
    .getByRole('button', { name: '确认此方案' })
    .click();

  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await workshop.getByRole('button', { name: '全屏查看 Agent 工坊' }).click();
  dialog = page.getByRole('dialog', { name: '简单苹果纸模创作 Agent 工坊全景' });
  scene = dialog.locator('.workshop-scene');
  await expect(scene).toHaveAttribute('data-workflow-stage', 'unfold');
  await expect(scene.locator('[data-scene-agent-control="agent-structure"]')).toHaveAttribute(
    'data-agent-status',
    'complete',
  );
  await expect(scene.locator('[data-scene-agent-control="agent-unfold"]')).toHaveAttribute(
    'data-agent-status',
    'working',
  );
  await expect(scene.locator('[data-workflow-step="structure"]')).toHaveAttribute(
    'data-workflow-state',
    'complete',
  );
  await expect(scene.locator('[data-workflow-step="unfold"]')).toHaveAttribute(
    'data-workflow-state',
    'active',
  );
  await expect(scene).toContainText('正在生成 A4 展开图');
  await expectWorkshopSceneAligned(dialog);
  await page.waitForTimeout(900);
  await page.screenshot({
    path: 'docs/qa/step-12/workshop-scene-after-confirm-1535x994.png',
    animations: 'disabled',
  });

  await dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' }).click();
  await page.getByRole('button', { name: '仓鼠纸模制作，制作中' }).click();
  await page.getByRole('button', { name: '平板电脑' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await workshop.getByRole('button', { name: '全屏查看 Agent 工坊' }).click();
  dialog = page.getByRole('dialog', { name: '仓鼠纸模制作 Agent 工坊全景' });
  scene = dialog.locator('.workshop-scene');
  await expect(scene).toHaveAttribute('data-session-id', 'session-hamster-keepsake');
  await expect(scene.locator('[data-scene-agent-control]')).toHaveCount(4);
  await expect(scene).toContainText('试装检查 Agent');
  await dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' }).click();
});

test('renders four interactive gallery artifacts with independent mock details', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  const stage = page.locator('.tool-stage');
  await expect(page.locator('.tool-switcher__count')).toContainText('+1');
  await page.getByRole('button', { name: '作品纸箱' }).click();
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  await expect(page.locator('.tool-switcher__count')).toHaveCount(0);

  const collection = page.getByRole('region', { name: '作品纸箱' });
  await expect(collection).toBeVisible();
  await expect(collection.locator('[data-display-id]')).toHaveCount(0);
  await expect(collection.locator('[data-artifact-id]')).toHaveCount(4);
  await expect(collection.getByRole('button')).toHaveCount(4);
  await expect(collection.getByRole('button', { name: '打开苹果作品详情' })).toHaveAttribute(
    'data-artifact-id',
    'artifact-apple-archive',
  );
  await expect(collection.locator('[data-artifact-id="artifact-apple-archive"]')).toHaveAttribute(
    'data-artifact-unread',
    'true',
  );
  expect(
    await collection.locator('[data-artifact-id="artifact-banana"]').evaluate((item) => ({
      left: (item as HTMLElement).style.left,
      top: (item as HTMLElement).style.top,
      width: (item as HTMLElement).style.width,
    })),
  ).toEqual({ left: '12%', top: '10%', width: '45%' });

  const bananaButton = collection.getByRole('button', { name: '打开香蕉作品详情' });
  await bananaButton.hover();
  await expect(bananaButton.locator('.gallery-collection__selection')).toHaveCount(0);
  expect(
    await bananaButton.evaluate((button) =>
      getComputedStyle(button).getPropertyValue('--gallery-scale').trim(),
    ),
  ).toBe('1.1');
  await page.screenshot({
    path: 'docs/qa/review-01/gallery-hover-1535x994.png',
    animations: 'disabled',
  });
  await page.mouse.move(1200, 120);
  await expect
    .poll(() =>
      collection.locator('img').evaluateAll((images) =>
        images.every((image) => {
          const element = image as HTMLImageElement;
          return element.complete && element.naturalWidth > 0 && element.naturalHeight > 0;
        }),
      ),
    )
    .toBe(true);

  for (const viewport of [
    { width: 1366, height: 768 },
    { width: 1535, height: 994 },
    { width: 1920, height: 1080 },
  ]) {
    await page.setViewportSize(viewport);
    const geometry = await collection.evaluate((region) => {
      const rect = (element: Element) => {
        const box = element.getBoundingClientRect();
        return { left: box.left, top: box.top, right: box.right, bottom: box.bottom };
      };
      const box = region.querySelector('.gallery-collection__box')!;
      return {
        region: rect(region),
        box: rect(box),
        items: [...region.querySelectorAll('[data-display-id], [data-artifact-id]')].map(rect),
      };
    });
    expect(geometry.box.left).toBeGreaterThanOrEqual(geometry.region.left - 1);
    expect(geometry.box.right).toBeLessThanOrEqual(geometry.region.right + 1);
    expect(geometry.box.top).toBeGreaterThanOrEqual(geometry.region.top - 1);
    for (const item of geometry.items) {
      expect(item.left).toBeGreaterThanOrEqual(geometry.box.left - 1);
      expect(item.right).toBeLessThanOrEqual(geometry.box.right + 1);
      expect(item.top).toBeGreaterThanOrEqual(geometry.box.top - 1);
      expect(item.bottom).toBeLessThanOrEqual(
        Math.min(geometry.box.bottom, geometry.region.bottom) + 1,
      );
    }
    await expectNoViewportOverflow(page);
  }

  await page.setViewportSize({ width: 1535, height: 994 });
  await page.screenshot({
    path: 'docs/qa/step-13/gallery-collection-1535x994.png',
    animations: 'disabled',
  });

  for (const artifact of [
    {
      button: '打开香蕉作品详情',
      dialog: '香蕉作品详情',
      heading: '香蕉 Banana',
      blueprint: /paperverse-apple-blueprint\.png/,
    },
    {
      button: '打开几何方块组作品详情',
      dialog: '几何方块组作品详情',
      heading: '几何方块组 Cube Pair',
      blueprint: /paperverse-apple-blueprint\.png/,
    },
    {
      button: '打开极简苹果作品详情',
      dialog: '极简苹果作品详情',
      heading: '极简苹果 Simple Apple',
      blueprint: /paperverse-apple-blueprint\.png/,
    },
  ]) {
    await collection.getByRole('button', { name: artifact.button }).click();
    const detail = page.getByRole('dialog', { name: artifact.dialog });
    await detail.getByRole('radio', { name: '信息模式' }).click();
    await expect(detail.getByRole('heading', { name: artifact.heading })).toBeVisible();
    await detail.getByRole('radio', { name: '2D 图纸' }).click();
    await expect(detail.locator('.artifact-info__preview-canvas img')).toHaveAttribute(
      'src',
      artifact.blueprint,
    );
    await detail.getByRole('button', { name: '关闭作品详情' }).click();
    await expect(detail).toBeHidden();
  }

  const appleButton = collection.getByRole('button', { name: '打开苹果作品详情' });
  await appleButton.click();
  const dialog = page.getByRole('dialog', { name: '苹果作品详情' });
  await expect(dialog).toBeVisible();
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute(
    'data-viewer-context',
    'gallery',
  );
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute('data-viewer-mode', 'sync');
  await expect(dialog.getByText('收藏集 / 3D 纸模型')).toBeVisible();
  await expect(collection.locator('[data-artifact-id="artifact-apple-archive"]')).toHaveAttribute(
    'data-artifact-unread',
    'false',
  );
  await dialog.getByRole('button', { name: '关闭作品详情' }).click();
  await expect(dialog).toBeHidden();
  await expect(appleButton).toBeFocused();

  await page.getByRole('button', { name: '创作桌面' }).click();
  await expect(stage).toHaveAttribute('data-tool-phase', 'idle');
  await expect(page.locator('.active-workspace')).toHaveAttribute(
    'data-session-id',
    'session-apple-active',
  );
});

test('completes gallery modes, file actions, sharing, printing, and remake', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as typeof window & { __paperverseShare?: ShareData };
    Object.defineProperty(navigator, 'share', {
      configurable: true,
      value: async (payload: ShareData) => {
        state.__paperverseShare = payload;
      },
    });
  });
  await page.setViewportSize({ width: 1535, height: 994 });
  await openActiveWorkspace(page);
  await page.getByRole('button', { name: '作品纸箱' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await page.getByRole('button', { name: '打开苹果作品详情' }).click();

  const dialog = page.getByRole('dialog', { name: '苹果作品详情' });
  const viewer = dialog.locator('.artifact-viewer');
  await expect(viewer).toHaveAttribute('data-viewer-context', 'gallery');
  await expect(viewer).toHaveAttribute('data-viewer-mode', 'sync');
  await expect(dialog.getByRole('link', { name: '下载 3D 模型图片' })).toHaveAttribute(
    'href',
    '/assets/downloads/paperverse-apple-model.png',
  );
  await expect(dialog.getByRole('link', { name: '下载 2D 展开图' })).toHaveAttribute(
    'href',
    '/assets/downloads/paperverse-apple-blueprint.png',
  );
  await page.screenshot({
    path: 'docs/qa/step-14/gallery-sync-1535x994.png',
    animations: 'disabled',
  });
  await dialog.getByRole('button', { name: '在 3D 模型中选择叶片' }).click();
  await expect(dialog.getByRole('button', { name: '在 2D 图纸中选择叶片' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );

  const downloadPromise = page.waitForEvent('download');
  await dialog.getByRole('link', { name: '下载 3D 模型图片' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe('paperverse-apple-model.png');
  const stream = await download.createReadStream();
  expect(stream).not.toBeNull();
  let downloadedBytes = 0;
  for await (const chunk of stream!) {
    downloadedBytes += chunk.length;
  }
  expect(downloadedBytes).toBeGreaterThan(1000);

  await page.evaluate(() => {
    const state = window as typeof window & { __paperversePrintCalls?: number };
    state.__paperversePrintCalls = 0;
    window.print = () => {
      state.__paperversePrintCalls = (state.__paperversePrintCalls ?? 0) + 1;
    };
  });
  await dialog.getByRole('button', { name: '打印 2D 展开图' }).click();
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as typeof window & { __paperversePrintCalls?: number }).__paperversePrintCalls,
      ),
    )
    .toBe(1);
  const printSheet = page.locator('[data-gallery-print-sheet]');
  await expect(printSheet).toHaveAttribute('data-print-target', 'blueprint');
  await expect(printSheet.locator('img[alt="苹果纸模展开图"]')).toHaveAttribute(
    'src',
    '/assets/downloads/paperverse-apple-blueprint.png',
  );
  await page.emulateMedia({ media: 'print' });
  await expect(printSheet).toHaveCSS('display', 'grid');
  await expect(page.locator('pv-app-shell')).toHaveCSS('display', 'none');
  await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
  await page.emulateMedia({ media: 'screen' });
  await expect(printSheet).toHaveCount(0);

  await dialog.getByRole('radio', { name: '信息模式' }).click();
  await expect(viewer).toHaveAttribute('data-viewer-mode', 'info');
  await expect(dialog.getByRole('heading', { name: '苹果 Apple' })).toBeVisible();
  await expect(dialog.getByText('完成于 2024.12.15')).toBeVisible();
  await expect(dialog.getByRole('meter', { name: '可制作性评分' })).toHaveAttribute(
    'aria-valuenow',
    '95',
  );
  await page.screenshot({
    path: 'docs/qa/step-14/gallery-info-1535x994.png',
    animations: 'disabled',
  });
  await dialog.getByRole('radio', { name: '2D 图纸' }).click();
  await expect(dialog.getByRole('img', { name: '苹果纸模展开图' }).first()).toBeVisible();
  await expect(dialog.getByRole('link', { name: '下载 2D 展开图' })).toHaveAttribute(
    'data-download-target',
    'blueprint-info',
  );

  await dialog.getByRole('button', { name: '分享' }).click();
  await expect(page.locator('.app-toast')).toContainText('作品已通过系统分享');
  const shared = await page.evaluate(
    () => (window as typeof window & { __paperverseShare?: ShareData }).__paperverseShare,
  );
  expect(shared?.title).toBe('Paperverse · 苹果');
  expect(shared?.url).toBe('http://127.0.0.1:4200/');

  await page.evaluate(() => {
    const state = window as typeof window & { __paperverseCopied?: string };
    Object.defineProperty(navigator, 'share', {
      configurable: true,
      value: async () => Promise.reject(new Error('share unavailable')),
    });
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: async (value: string) => {
          state.__paperverseCopied = value;
        },
      },
    });
  });
  await dialog.getByRole('button', { name: '分享' }).click();
  await expect(page.locator('.app-toast')).toContainText('分享链接已复制');
  await expect(page.locator('.app-toast')).toHaveCSS('pointer-events', 'none');
  expect(
    await page.evaluate(
      () => (window as typeof window & { __paperverseCopied?: string }).__paperverseCopied,
    ),
  ).toBe('http://127.0.0.1:4200/');

  await dialog.getByRole('button', { name: '再做一个' }).click();
  await expect(dialog).toBeHidden();
  await expect(page.locator('.active-workspace')).toHaveCount(0);
  await expect(page.locator('.empty-workspace')).toHaveAttribute('data-empty-mode', 'project');
  await expect(page.getByRole('heading', { name: '开始这个纸模项目' })).toBeVisible();
  await expect(page.locator('.sidebar__record')).toHaveCount(4);
  await expect(page.locator('.sidebar__record').first()).toContainText('未命名纸模');
  await expect(page.getByText('简单苹果纸模创作').first()).toBeVisible();
  await expect(page.locator('.chat__conversation')).toContainText('想把什么想法折成纸模');
  await expect(page.getByPlaceholder('输入内容...')).toBeFocused();
});

test('keeps reduced-motion and print foundations active', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await openEmptyWorkspace(page);
  const objectMotionDuration = await page.evaluate(() =>
    getComputedStyle(document.documentElement).getPropertyValue('--pv-motion-object').trim(),
  );
  expect(objectMotionDuration).toBe('1ms');

  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await page.getByRole('button', { name: '作品纸箱' }).click();
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  await expect(page.locator('.tool-stage')).toHaveCSS('transform', 'none');

  await page.emulateMedia({ media: 'print' });
  const printBackgroundImage = await page.evaluate(
    () => getComputedStyle(document.querySelector('main')!).backgroundImage,
  );
  expect(printBackgroundImage).toBe('none');
});

test('keeps every Dev frame reachable in a canonical visual state', async ({ page }) => {
  await page.setViewportSize({ width: 1535, height: 982 });
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);
  await captureStep15(page, '01-splash-landing-1535x982');

  await page.setViewportSize({ width: 1535, height: 994 });
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.getByRole('heading', { name: '开始你的第一个纸模项目' })).toBeVisible();
  await captureStep15(page, '02-desktop-empty-1535x994');

  await page.getByRole('button', { name: '开始设计', exact: true }).click();
  await expect(page.locator('.active-workspace')).toHaveAttribute(
    'data-session-id',
    'session-apple-active',
  );
  await captureStep15(page, '03-desktop-active-1535x994');

  await page.getByRole('button', { name: '打开用户菜单' }).click();
  const menu = page.getByRole('menu', { name: '用户菜单' });
  await expect(menu).toBeVisible();
  await captureStep15(page, '04-user-dropdown-1535x994');

  await menu.getByRole('menuitem', { name: /个人中心/ }).click();
  let dialog = page.getByRole('dialog', { name: '个人中心' });
  await expect(dialog).toBeVisible();
  await expect(page.locator('.pv-tooltip')).toHaveCount(0);
  await captureStep15(page, '05-profile-modal-1535x994');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();

  await page.getByRole('button', { name: '打开用户菜单' }).click();
  await page.getByRole('menuitem', { name: /设置/ }).click();
  dialog = page.getByRole('dialog', { name: '设置' });
  await expect(dialog.getByRole('radio', { name: '浅色 Light' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('switch', { name: '邮件通知' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(page.locator('.pv-tooltip')).toHaveCount(0);
  await captureStep15(page, '06-settings-modal-1535x994');
  await dialog.getByRole('button', { name: /取消/ }).click();

  await selectTool(page, '平板电脑');
  await expect(page.locator('pv-workshop-status')).toBeVisible();
  await captureStep15(page, '07-tablet-workshop-status-1535x994');

  await page.getByRole('button', { name: '全屏查看 Agent 工坊' }).click();
  dialog = page.getByRole('dialog', { name: '简单苹果纸模创作 Agent 工坊全景' });
  await expect(dialog).toBeVisible();
  await expect(
    dialog.getByRole('group', { name: '可交互的 Paperverse 3D Agent 工坊全景' }),
  ).toHaveAttribute('data-render-state', 'ready');
  await page.waitForTimeout(900);
  await captureStep15(page, '08-tablet-workshop-scene-1535x994');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();

  await selectTool(page, '作品纸箱');
  await expect(page.locator('pv-gallery-collection')).toBeVisible();
  await captureStep15(page, '09-gallery-collection-1535x994');

  await page.getByRole('button', { name: '打开苹果作品详情' }).click();
  dialog = page.getByRole('dialog', { name: '苹果作品详情' });
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute('data-viewer-mode', 'sync');
  await captureStep15(page, '10-gallery-sync-1535x994');
  await dialog.getByRole('radio', { name: '信息模式' }).click();
  await expect(dialog.locator('.artifact-viewer')).toHaveAttribute('data-viewer-mode', 'info');
  await captureStep15(page, '11-gallery-info-1535x994');
});

test('keeps active, tablet, gallery, and info surfaces bounded at desktop extremes', async ({
  page,
}) => {
  const viewports = [
    { width: 1366, height: 768 },
    { width: 1920, height: 1080 },
  ];

  for (const viewport of viewports) {
    await page.setViewportSize(viewport);
    await openActiveWorkspace(page);
    await expectShellRegionsDoNotOverlap(page);
    await captureStep15(page, `active-${viewport.width}x${viewport.height}`);

    await selectTool(page, '平板电脑');
    await expect(page.locator('pv-workshop-status')).toBeVisible();
    await expectShellRegionsDoNotOverlap(page);
    await captureStep15(page, `tablet-${viewport.width}x${viewport.height}`);

    await selectTool(page, '作品纸箱');
    await expect(page.locator('pv-gallery-collection')).toBeVisible();
    await expectShellRegionsDoNotOverlap(page);
    await captureStep15(page, `gallery-${viewport.width}x${viewport.height}`);

    await page.getByRole('button', { name: '打开苹果作品详情' }).click();
    const dialog = page.getByRole('dialog', { name: '苹果作品详情' });
    await dialog.getByRole('radio', { name: '信息模式' }).click();
    const box = await dialog.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(23);
    expect(box!.y).toBeGreaterThanOrEqual(23);
    expect(box!.x + box!.width).toBeLessThanOrEqual(viewport.width - 23);
    expect(box!.y + box!.height).toBeLessThanOrEqual(viewport.height - 23);
    await captureStep15(page, `gallery-info-${viewport.width}x${viewport.height}`);
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
  }
});

test('supports the primary workflow by keyboard and exposes complete accessibility contracts', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1535, height: 994 });
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);

  const landingStart = page.getByRole('button', { name: '开始', exact: true });
  for (let index = 0; index < 20; index += 1) {
    await page.keyboard.press('Tab');
    if (await landingStart.evaluate((element) => element === document.activeElement)) {
      break;
    }
  }
  await expect(landingStart).toBeFocused();
  await expect
    .poll(() => landingStart.evaluate((element) => getComputedStyle(element).outlineStyle))
    .not.toBe('none');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: '开始你的第一个纸模项目' })).toBeVisible();

  const create = page.getByRole('button', { name: '开始设计', exact: true });
  await create.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('.active-workspace')).toHaveAttribute(
    'data-session-id',
    'session-apple-active',
  );

  const unnamedControls = await page.evaluate(() =>
    [
      ...document.querySelectorAll<HTMLElement>(
        'button, a[href], input, textarea, select, [role="button"]',
      ),
    ]
      .filter((element) => {
        const style = getComputedStyle(element);
        const box = element.getBoundingClientRect();
        return (
          style.display !== 'none' &&
          style.visibility !== 'hidden' &&
          box.width > 0 &&
          box.height > 0
        );
      })
      .filter((element) => {
        const labelledBy = element.getAttribute('aria-labelledby');
        const labelledText = labelledBy
          ? labelledBy
              .split(/\s+/)
              .map((id) => document.getElementById(id)?.textContent ?? '')
              .join(' ')
          : '';
        const labels =
          element instanceof HTMLInputElement ||
          element instanceof HTMLTextAreaElement ||
          element instanceof HTMLSelectElement
            ? [...(element.labels ?? [])].map((label) => label.textContent ?? '').join(' ')
            : '';
        return ![
          element.getAttribute('aria-label'),
          labelledText,
          labels,
          element.textContent,
          element.getAttribute('placeholder'),
          element.getAttribute('title'),
        ].some((value) => value?.trim());
      })
      .map((element) => element.outerHTML.slice(0, 180)),
  );
  expect(unnamedControls).toEqual([]);
  await expectRenderedImagesReady(page);

  const noteContent = page.locator('[data-note-kind="goal"] .sticky-note__content');
  await noteContent.focus();
  await noteContent.press('F2');
  let noteEditor = page.getByRole('textbox', { name: '编辑目标便利贴' });
  await expect(noteEditor).toBeFocused();
  await noteEditor.fill('不保存的键盘修改');
  await page.keyboard.press('Escape');
  await expect(noteContent).toBeFocused();
  await expect(noteContent).not.toContainText('不保存的键盘修改');

  await noteContent.press('Enter');
  noteEditor = page.getByRole('textbox', { name: '编辑目标便利贴' });
  await noteEditor.fill('键盘确认的苹果纸模目标');
  await page.keyboard.press('Control+Enter');
  await expect(noteContent).toBeFocused();
  await expect(noteContent).toContainText('键盘确认的苹果纸模目标');

  const tabletButton = page.getByRole('button', { name: '平板电脑' });
  await tabletButton.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  const fullscreen = page.getByRole('button', { name: '全屏查看 Agent 工坊' });
  await fullscreen.focus();
  await page.keyboard.press('Enter');
  let dialog = page.getByRole('dialog', { name: '简单苹果纸模创作 Agent 工坊全景' });
  await expect(dialog.getByRole('button', { name: '关闭全屏 Agent 工坊' })).toBeFocused();
  await expect(page.locator('.pv-tooltip')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(fullscreen).toBeFocused();

  const galleryButton = page.getByRole('button', { name: '作品纸箱' });
  await galleryButton.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('.tool-stage')).toHaveAttribute('data-tool-phase', 'idle');
  const artifactButton = page.getByRole('button', { name: '打开苹果作品详情' });
  await artifactButton.focus();
  await page.keyboard.press('Enter');
  dialog = page.getByRole('dialog', { name: '苹果作品详情' });
  await expect(dialog.getByRole('button', { name: '关闭作品详情' })).toBeFocused();
  await expect(page.locator('.pv-tooltip')).toHaveCount(0);

  const syncMode = dialog.getByRole('radio', { name: '同步模式' });
  await syncMode.focus();
  await syncMode.press('ArrowRight');
  const infoMode = dialog.getByRole('radio', { name: '信息模式' });
  await expect(infoMode).toHaveAttribute('aria-checked', 'true');
  await expect(infoMode).toBeFocused();
  const preview3d = dialog.getByRole('radio', { name: '3D 预览' });
  await preview3d.focus();
  await preview3d.press('ArrowLeft');
  await expect(dialog.getByRole('radio', { name: '2D 图纸' })).toHaveAttribute(
    'aria-checked',
    'true',
  );
  await expect(dialog.getByRole('img', { name: '苹果纸模展开图' }).first()).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(artifactButton).toBeFocused();

  const contrastRatios = await page.evaluate(() => {
    const root = getComputedStyle(document.documentElement);
    const parse = (value: string) => {
      const normalized = value.trim();
      const hex = normalized.match(/^#([\da-f]{2})([\da-f]{2})([\da-f]{2})$/i);
      const channels = hex
        ? hex.slice(1).map((channel) => Number.parseInt(channel, 16))
        : (normalized
            .match(/[\d.]+/g)
            ?.slice(0, 3)
            .map(Number) ?? [0, 0, 0]);
      return channels.map((channel) => {
        const normalized = channel / 255;
        return normalized <= 0.04045
          ? normalized / 12.92
          : Math.pow((normalized + 0.055) / 1.055, 2.4);
      });
    };
    const luminance = (value: string) => {
      const [red, green, blue] = parse(value);
      return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    };
    const ratio = (first: string, second: string) => {
      const values = [luminance(first), luminance(second)].sort((a, b) => b - a);
      return (values[0] + 0.05) / (values[1] + 0.05);
    };
    const white = root.getPropertyValue('--pv-color-surface');
    return {
      bodyText: ratio(root.getPropertyValue('--pv-color-text'), white),
      mutedText: ratio(root.getPropertyValue('--pv-color-text-muted'), white),
      primaryAction: ratio(root.getPropertyValue('--pv-color-accent-600'), white),
      darkAction: ratio(root.getPropertyValue('--pv-color-brand-800'), white),
    };
  });
  expect(Math.min(...Object.values(contrastRatios))).toBeGreaterThanOrEqual(4.5);
});
