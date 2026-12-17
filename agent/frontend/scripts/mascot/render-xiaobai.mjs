import { createServer } from 'node:http';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, extname, resolve, sep } from 'node:path';

import { chromium } from '@playwright/test';

const repoRoot = resolve(import.meta.dirname, '../..');
const rendererRoot = resolve(repoRoot, 'scripts/mascot');
const threeRoot = resolve(repoRoot, 'node_modules/three');

const framesFlag = process.argv.indexOf('--frames-dir');
const framesDir = framesFlag >= 0 ? resolve(process.argv[framesFlag + 1] ?? '') : null;
if (framesFlag >= 0 && !process.argv[framesFlag + 1]) {
  throw new Error('--frames-dir requires a path');
}

const outputByName = new Map([
  ['xiaobai-rig.glb', resolve(repoRoot, 'assets-source/mascot/xiaobai/model/xiaobai-rig.glb')],
  [
    'animation-manifest.json',
    resolve(repoRoot, 'assets-source/mascot/xiaobai/model/animation-manifest.json'),
  ],
  ['spritesheet.png', resolve(repoRoot, 'public/assets/animations/mascot/xiaobai/spritesheet.png')],
  ['contact-sheet.png', resolve(repoRoot, 'docs/qa/mascot-v3/contact-sheet.png')],
]);

const contentType = (path) => {
  switch (extname(path)) {
    case '.html':
      return 'text/html; charset=utf-8';
    case '.js':
      return 'text/javascript; charset=utf-8';
    default:
      return 'application/octet-stream';
  }
};

const safeVendorPath = (requestPath) => {
  const path = resolve(threeRoot, requestPath.replace('/vendor/three/', ''));
  return path === threeRoot || path.startsWith(`${threeRoot}${sep}`) ? path : null;
};

const server = createServer(async (request, response) => {
  try {
    const url = new URL(request.url ?? '/', 'http://127.0.0.1');
    let path;
    if (url.pathname === '/' || url.pathname === '/xiaobai-renderer.html') {
      path = resolve(rendererRoot, 'xiaobai-renderer.html');
    } else if (url.pathname === '/xiaobai-renderer.js') {
      path = resolve(rendererRoot, 'xiaobai-renderer.js');
    } else if (url.pathname.startsWith('/vendor/three/')) {
      path = safeVendorPath(decodeURIComponent(url.pathname));
    }

    if (!path) {
      response.writeHead(404).end('Not found');
      return;
    }

    response.writeHead(200, { 'content-type': contentType(path) });
    response.end(await readFile(path));
  } catch (error) {
    response.writeHead(500).end(error instanceof Error ? error.message : String(error));
  }
});

await new Promise((resolveListen) => server.listen(0, '127.0.0.1', resolveListen));
const address = server.address();
if (!address || typeof address === 'string') {
  server.close();
  throw new Error('Could not bind the Xiaobai render server');
}

const saveArtifact = async (name, base64) => {
  let output = outputByName.get(name);
  if (!output && name.startsWith('frames/') && framesDir) {
    const relative = name.slice('frames/'.length);
    const candidate = resolve(framesDir, relative);
    if (candidate === framesDir || !candidate.startsWith(`${framesDir}${sep}`)) {
      throw new Error(`Unsafe frame output: ${name}`);
    }
    output = candidate;
  }
  if (!output) {
    throw new Error(`Unexpected Xiaobai artifact: ${name}`);
  }

  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, Buffer.from(base64, 'base64'));
  return output;
};

let browser;
try {
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({
    viewport: { width: 1600, height: 2200 },
    deviceScaleFactor: 1,
  });
  page.on('console', (message) => {
    if (message.type() === 'error') process.stderr.write(`${message.text()}\n`);
  });
  page.on('pageerror', (error) => process.stderr.write(`${error.stack ?? error.message}\n`));
  await page.exposeFunction('saveXiaobaiArtifact', saveArtifact);
  await page.goto(`http://127.0.0.1:${address.port}/xiaobai-renderer.html`);
  await page.waitForFunction(() => Boolean(window.xiaobaiRendererReady));
  const result = await page.evaluate((options) => window.renderXiaobaiAssets(options), {
    emitFrames: Boolean(framesDir),
  });

  const manifestPath = outputByName.get('animation-manifest.json');
  await mkdir(dirname(manifestPath), { recursive: true });
  await writeFile(manifestPath, `${JSON.stringify(result.manifest, null, 2)}\n`);

  process.stdout.write(
    `${JSON.stringify(
      {
        ok: true,
        atlas: outputByName.get('spritesheet.png'),
        model: outputByName.get('xiaobai-rig.glb'),
        manifest: manifestPath,
        contactSheet: outputByName.get('contact-sheet.png'),
        frames: framesDir,
        ...result.summary,
      },
      null,
      2,
    )}\n`,
  );
} finally {
  await browser?.close();
  await new Promise((resolveClose) => server.close(resolveClose));
}
