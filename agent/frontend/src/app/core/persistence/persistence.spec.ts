import { TestBed } from '@angular/core/testing';

import { DEFAULT_LOCAL_SETTINGS } from '../models';
import { NotesPersistenceService } from './notes-persistence.service';
import {
  PERSISTENCE_SCHEMA_VERSION,
  SETTINGS_STORAGE_KEY,
  notesStorageKey,
} from './persistence-keys';
import { SettingsPersistenceService } from './settings-persistence.service';
import { BROWSER_STORAGE } from './storage.tokens';
import { MemoryStorage } from '../testing/memory-storage';

describe('versioned persistence', () => {
  let storage: MemoryStorage;

  beforeEach(() => {
    storage = new MemoryStorage();
    TestBed.configureTestingModule({
      providers: [{ provide: BROWSER_STORAGE, useValue: storage }],
    });
  });

  it('round-trips note layout and user content', () => {
    const persistence = TestBed.inject(NotesPersistenceService);
    const notes = [
      {
        id: 'note-test-goal',
        kind: 'goal' as const,
        title: '目标便利贴',
        content: '我的手动版本',
        color: 'mint' as const,
        position: { x: 120, y: 180 },
        zIndex: 9,
        source: 'user' as const,
        lastUpdatedAt: '2026-07-19T00:00:00.000Z',
      },
    ];

    expect(persistence.save('session-test', notes)).toBe(true);
    expect(persistence.load('session-test')).toEqual([
      {
        id: 'note-test-goal',
        position: { x: 120, y: 180 },
        zIndex: 9,
        userContent: {
          content: '我的手动版本',
          lastUpdatedAt: '2026-07-19T00:00:00.000Z',
        },
      },
    ]);
  });

  it('falls back for malformed JSON, incompatible versions, and invalid coordinates', () => {
    const persistence = TestBed.inject(NotesPersistenceService);
    const key = notesStorageKey('session-broken');

    storage.setItem(key, '{broken');
    expect(persistence.load('session-broken')).toEqual([]);

    storage.setItem(key, JSON.stringify({ schemaVersion: 999, payload: [] }));
    expect(persistence.load('session-broken')).toEqual([]);

    storage.setItem(
      key,
      JSON.stringify({
        schemaVersion: PERSISTENCE_SCHEMA_VERSION,
        payload: [{ id: 'note', position: { x: -1, y: 20 }, zIndex: 2 }],
      }),
    );
    expect(persistence.load('session-broken')).toEqual([]);
  });

  it('validates settings before exposing them', () => {
    const persistence = TestBed.inject(SettingsPersistenceService);
    expect(persistence.save(DEFAULT_LOCAL_SETTINGS)).toBe(true);
    expect(persistence.load()).toEqual(DEFAULT_LOCAL_SETTINGS);

    storage.setItem(
      SETTINGS_STORAGE_KEY,
      JSON.stringify({
        schemaVersion: PERSISTENCE_SCHEMA_VERSION,
        payload: { ...DEFAULT_LOCAL_SETTINGS, theme: 'neon' },
      }),
    );
    expect(persistence.load()).toBeNull();
  });
});
