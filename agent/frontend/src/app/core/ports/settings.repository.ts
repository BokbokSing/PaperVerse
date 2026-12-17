import { InjectionToken } from '@angular/core';

import { LocalSettings } from '../models';

export interface SettingsRepository {
  load(): Promise<LocalSettings>;
  save(settings: LocalSettings): Promise<void>;
}

export const SETTINGS_REPOSITORY = new InjectionToken<SettingsRepository>('SettingsRepository');
