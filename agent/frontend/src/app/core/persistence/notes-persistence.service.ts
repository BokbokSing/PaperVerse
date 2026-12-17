import { Injectable, inject } from '@angular/core';

import { StickyNote } from '../models';
import { PERSISTENCE_SCHEMA_VERSION, notesStorageKey } from './persistence-keys';
import { isFiniteNumber, isRecord } from './type-guards';
import { VersionedStorageService } from './versioned-storage.service';

export interface PersistedNotePatch {
  readonly id: string;
  readonly position: { readonly x: number; readonly y: number };
  readonly zIndex: number;
  readonly customNote?: StickyNote;
  readonly userContent?: {
    readonly content: string;
    readonly lastUpdatedAt: string;
  };
}

@Injectable({ providedIn: 'root' })
export class NotesPersistenceService {
  private readonly storage = inject(VersionedStorageService);

  load(sessionId: string): readonly PersistedNotePatch[] {
    return (
      this.storage.read(
        notesStorageKey(sessionId),
        PERSISTENCE_SCHEMA_VERSION,
        isPersistedNotePatchArray,
      ) ?? []
    );
  }

  save(sessionId: string, notes: readonly StickyNote[]): boolean {
    const patches: readonly PersistedNotePatch[] = notes.map((note) => ({
      id: note.id,
      position: note.position,
      zIndex: note.zIndex,
      ...(note.kind === 'custom'
        ? { customNote: note }
        : note.source === 'user'
          ? {
              userContent: {
                content: note.content,
                lastUpdatedAt: note.lastUpdatedAt,
              },
            }
          : {}),
    }));
    return this.storage.write(notesStorageKey(sessionId), PERSISTENCE_SCHEMA_VERSION, patches);
  }
}

function isPersistedNotePatchArray(value: unknown): value is readonly PersistedNotePatch[] {
  return Array.isArray(value) && value.every(isPersistedNotePatch);
}

function isPersistedNotePatch(value: unknown): value is PersistedNotePatch {
  if (
    !isRecord(value) ||
    typeof value['id'] !== 'string' ||
    !isRecord(value['position']) ||
    !isFiniteNumber(value['position']['x']) ||
    value['position']['x'] < 0 ||
    value['position']['x'] > 2000 ||
    !isFiniteNumber(value['position']['y']) ||
    value['position']['y'] < 0 ||
    value['position']['y'] > 2000 ||
    !isFiniteNumber(value['zIndex']) ||
    value['zIndex'] < 0 ||
    value['zIndex'] > 1_000_000
  ) {
    return false;
  }

  const customNote = value['customNote'];
  if (customNote !== undefined && !isPersistedCustomNote(customNote)) {
    return false;
  }

  const userContent = value['userContent'];
  return (
    userContent === undefined ||
    (isRecord(userContent) &&
      typeof userContent['content'] === 'string' &&
      typeof userContent['lastUpdatedAt'] === 'string')
  );
}

function isPersistedCustomNote(value: unknown): value is StickyNote {
  const colors = new Set(['mint', 'yellow', 'pink', 'blue', 'lilac']);
  return (
    isRecord(value) &&
    typeof value['id'] === 'string' &&
    value['kind'] === 'custom' &&
    typeof value['title'] === 'string' &&
    value['title'].length <= 200 &&
    typeof value['content'] === 'string' &&
    value['content'].length <= 5000 &&
    typeof value['color'] === 'string' &&
    colors.has(value['color']) &&
    isRecord(value['position']) &&
    isFiniteNumber(value['position']['x']) &&
    value['position']['x'] >= 0 &&
    value['position']['x'] <= 2000 &&
    isFiniteNumber(value['position']['y']) &&
    value['position']['y'] >= 0 &&
    value['position']['y'] <= 2000 &&
    isFiniteNumber(value['zIndex']) &&
    value['zIndex'] >= 0 &&
    value['zIndex'] <= 1_000_000 &&
    value['source'] === 'user' &&
    typeof value['lastUpdatedAt'] === 'string'
  );
}
