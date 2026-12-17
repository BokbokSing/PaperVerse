import { TestBed } from '@angular/core/testing';

import { provideMockAdapters } from '../adapters/mock/mock-adapter.providers';
import { DEFAULT_LOCAL_SETTINGS } from '../models';
import { BROWSER_STORAGE } from '../persistence/storage.tokens';
import { MemoryStorage } from '../testing/memory-storage';
import { SettingsStore } from './settings.store';

function configureSettingsStore(storage: Storage | null): SettingsStore {
  TestBed.configureTestingModule({
    providers: [provideMockAdapters(), { provide: BROWSER_STORAGE, useValue: storage }],
  });
  return TestBed.inject(SettingsStore);
}

describe('SettingsStore', () => {
  it('keeps modal draft values separate until save', async () => {
    const store = configureSettingsStore(new MemoryStorage());
    await store.load();

    store.updateDraft({ theme: 'dark', emailNotifications: false });
    expect(store.isDirty()).toBe(true);
    expect(store.saved()).toEqual(DEFAULT_LOCAL_SETTINGS);
    store.discardDraft();
    expect(store.isDirty()).toBe(false);

    store.updateDraft({ systemNotifications: false });
    expect(await store.saveDraft()).toBe(true);
    expect(store.saved().systemNotifications).toBe(false);
  });

  it('restores saved settings in a new store instance', async () => {
    const storage = new MemoryStorage();
    let store = configureSettingsStore(storage);
    await store.load();
    store.updateDraft({ language: 'en-US', theme: 'dark' });
    await store.saveDraft();

    TestBed.resetTestingModule();
    store = configureSettingsStore(storage);
    await store.load();
    expect(store.saved()).toMatchObject({ language: 'en-US', theme: 'dark' });
  });

  it('falls back from corrupt settings and reports unavailable storage on save', async () => {
    const storage = new MemoryStorage();
    storage.setItem('paperverse:v1:settings', '{bad');
    let store = configureSettingsStore(storage);
    await store.load();
    expect(store.saved()).toEqual(DEFAULT_LOCAL_SETTINGS);

    TestBed.resetTestingModule();
    store = configureSettingsStore(null);
    await store.load();
    store.updateDraft({ theme: 'dark' });
    expect(await store.saveDraft()).toBe(false);
    expect(store.error()).toContain('保存失败');
  });
});
