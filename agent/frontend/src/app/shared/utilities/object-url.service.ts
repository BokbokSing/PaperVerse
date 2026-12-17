import { DOCUMENT } from '@angular/common';
import { Injectable, inject } from '@angular/core';

@Injectable({ providedIn: 'root' })
export class ObjectUrlService {
  private readonly document = inject(DOCUMENT);

  create(file: Blob): string {
    const urlApi = this.document.defaultView?.URL;
    if (!urlApi?.createObjectURL) {
      throw new Error('Object URLs are unavailable in this browser.');
    }
    return urlApi.createObjectURL(file);
  }

  revoke(url: string): void {
    this.document.defaultView?.URL.revokeObjectURL?.(url);
  }
}
