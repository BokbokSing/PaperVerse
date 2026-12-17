import { TestBed } from '@angular/core/testing';

import { BrowserActionsService } from './browser-actions.service';

describe('BrowserActionsService', () => {
  const navigator = window.navigator;
  let shareDescriptor: PropertyDescriptor | undefined;
  let clipboardDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
    TestBed.configureTestingModule({});
    shareDescriptor = Object.getOwnPropertyDescriptor(navigator, 'share');
    clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  });

  afterEach(() => {
    restoreProperty('share', shareDescriptor);
    restoreProperty('clipboard', clipboardDescriptor);
  });

  it('prefers the system share API when it resolves', async () => {
    const share = vi.fn().mockResolvedValue(undefined);
    defineProperty('share', share);
    const service = TestBed.inject(BrowserActionsService);
    const payload = { title: '苹果', text: '纸模', url: 'https://paperverse.test/demo' };

    await expect(service.shareOrCopy(payload)).resolves.toBe('shared');
    expect(share).toHaveBeenCalledWith(payload);
  });

  it('copies the URL when system sharing rejects', async () => {
    defineProperty('share', vi.fn().mockRejectedValue(new Error('not available')));
    const writeText = vi.fn().mockResolvedValue(undefined);
    defineProperty('clipboard', { writeText });
    const service = TestBed.inject(BrowserActionsService);

    await expect(
      service.shareOrCopy({ title: '苹果', text: '纸模', url: 'https://paperverse.test/demo' }),
    ).resolves.toBe('copied');
    expect(writeText).toHaveBeenCalledWith('https://paperverse.test/demo');
  });

  function defineProperty(key: 'share' | 'clipboard', value: unknown): void {
    Object.defineProperty(navigator, key, { configurable: true, value });
  }

  function restoreProperty(
    key: 'share' | 'clipboard',
    descriptor: PropertyDescriptor | undefined,
  ): void {
    if (descriptor) {
      Object.defineProperty(navigator, key, descriptor);
    } else {
      delete (navigator as unknown as Record<string, unknown>)[key];
    }
  }
});
