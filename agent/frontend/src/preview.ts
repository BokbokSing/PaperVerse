import { provideBrowserGlobalErrorListeners } from '@angular/core';
import { bootstrapApplication } from '@angular/platform-browser';

import { AppComponent } from './app/app';
import { provideMockAdapters } from './app/core/adapters/mock/mock-adapter.providers';

// Only the explicit preview target uses fixtures. The default app still uses the product API.
document.title = 'PaperVerse · Sample workspace';
const badge = document.createElement('div');
badge.textContent = 'DEMO · 模拟数据';
badge.style.cssText =
  'position:fixed;bottom:0;left:0;padding:2px 8px;color:white;background:#143f36;' +
  'font:600 11px/16px system-ui;letter-spacing:0.04em;z-index:10000;pointer-events:none';
document.body.appendChild(badge);

bootstrapApplication(AppComponent, {
  providers: [provideBrowserGlobalErrorListeners(), provideMockAdapters()],
}).catch((error: unknown) => console.error(error));
