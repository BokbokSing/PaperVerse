import { DOCUMENT } from '@angular/common';
import { Injectable, inject } from '@angular/core';

export interface BrowserSharePayload {
  readonly title: string;
  readonly text: string;
  readonly url: string;
}

export type BrowserShareResult = 'shared' | 'copied' | 'unavailable';

@Injectable({ providedIn: 'root' })
export class BrowserActionsService {
  private readonly document = inject(DOCUMENT);

  async shareOrCopy(payload: BrowserSharePayload): Promise<BrowserShareResult> {
    const navigator = this.document.defaultView?.navigator;
    if (!navigator) {
      return 'unavailable';
    }

    if (typeof navigator.share === 'function') {
      try {
        await navigator.share(payload);
        return 'shared';
      } catch {
        // Rejected or unavailable system share falls through to the deterministic link fallback.
      }
    }

    if (
      (await this.copyWithClipboard(navigator, payload.url)) ||
      this.copyWithSelection(payload.url)
    ) {
      return 'copied';
    }
    return 'unavailable';
  }

  private async copyWithClipboard(navigator: Navigator, value: string): Promise<boolean> {
    if (!navigator.clipboard?.writeText) {
      return false;
    }
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch {
      return false;
    }
  }

  private copyWithSelection(value: string): boolean {
    const textarea = this.document.createElement('textarea');
    textarea.value = value;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    this.document.body.appendChild(textarea);
    textarea.select();
    try {
      return this.document.execCommand('copy');
    } catch {
      return false;
    } finally {
      textarea.remove();
    }
  }
}
