import { Injectable, computed, inject, signal } from '@angular/core';

import { DEFAULT_LOCAL_SETTINGS, LocalSettings } from '../models';
import { SETTINGS_REPOSITORY } from '../ports';

@Injectable({ providedIn: 'root' })
export class SettingsStore {
  private readonly repository = inject(SETTINGS_REPOSITORY);
  private readonly savedState = signal<LocalSettings>(DEFAULT_LOCAL_SETTINGS);
  private readonly draftState = signal<LocalSettings>(DEFAULT_LOCAL_SETTINGS);
  private readonly loadedState = signal(false);
  private readonly savingState = signal(false);
  private readonly errorState = signal<string | null>(null);

  readonly saved = this.savedState.asReadonly();
  readonly draft = this.draftState.asReadonly();
  readonly isLoaded = this.loadedState.asReadonly();
  readonly isSaving = this.savingState.asReadonly();
  readonly error = this.errorState.asReadonly();
  readonly isDirty = computed(() => !settingsEqual(this.savedState(), this.draftState()));

  async load(): Promise<void> {
    try {
      const settings = await this.repository.load();
      this.savedState.set(settings);
      this.draftState.set({ ...settings });
      this.errorState.set(null);
    } catch {
      this.savedState.set(DEFAULT_LOCAL_SETTINGS);
      this.draftState.set({ ...DEFAULT_LOCAL_SETTINGS });
      this.errorState.set('设置读取失败，已使用默认值。');
    } finally {
      this.loadedState.set(true);
    }
  }

  beginDraft(): void {
    this.draftState.set({ ...this.savedState() });
    this.errorState.set(null);
  }

  updateDraft(patch: Partial<LocalSettings>): void {
    this.draftState.update((draft) => ({ ...draft, ...patch }));
  }

  discardDraft(): void {
    this.draftState.set({ ...this.savedState() });
    this.errorState.set(null);
  }

  async saveDraft(): Promise<boolean> {
    if (this.savingState()) {
      return false;
    }
    this.savingState.set(true);
    this.errorState.set(null);
    const draft = { ...this.draftState() };
    try {
      await this.repository.save(draft);
      this.savedState.set(draft);
      return true;
    } catch {
      this.errorState.set('设置保存失败，请重试。');
      return false;
    } finally {
      this.savingState.set(false);
    }
  }
}

function settingsEqual(left: LocalSettings, right: LocalSettings): boolean {
  return (
    left.language === right.language &&
    left.theme === right.theme &&
    left.emailNotifications === right.emailNotifications &&
    left.systemNotifications === right.systemNotifications
  );
}
