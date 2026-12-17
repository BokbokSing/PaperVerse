import { Injectable, inject } from '@angular/core';

import { BROWSER_STORAGE } from './storage.tokens';
import { isRecord } from './type-guards';

interface StorageEnvelope {
  readonly schemaVersion: number;
  readonly payload: unknown;
}

@Injectable({ providedIn: 'root' })
export class VersionedStorageService {
  private readonly storage = inject(BROWSER_STORAGE);

  read<T>(key: string, schemaVersion: number, isPayload: (value: unknown) => value is T): T | null {
    try {
      const raw = this.storage?.getItem(key);
      if (!raw) {
        return null;
      }
      const parsed: unknown = JSON.parse(raw);
      if (!isStorageEnvelope(parsed) || parsed.schemaVersion !== schemaVersion) {
        return null;
      }
      return isPayload(parsed.payload) ? parsed.payload : null;
    } catch {
      return null;
    }
  }

  write<T>(key: string, schemaVersion: number, payload: T): boolean {
    try {
      const envelope: StorageEnvelope = { schemaVersion, payload };
      this.storage?.setItem(key, JSON.stringify(envelope));
      return this.storage !== null;
    } catch {
      return false;
    }
  }

  remove(key: string): void {
    try {
      this.storage?.removeItem(key);
    } catch {
      // Storage failures are non-fatal; fixtures remain the source fallback.
    }
  }
}

function isStorageEnvelope(value: unknown): value is StorageEnvelope {
  return (
    isRecord(value) &&
    typeof value['schemaVersion'] === 'number' &&
    Object.prototype.hasOwnProperty.call(value, 'payload')
  );
}
