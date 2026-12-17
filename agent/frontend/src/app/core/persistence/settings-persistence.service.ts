import { Injectable, inject } from '@angular/core';

import { LocalSettings } from '../models';
import { PERSISTENCE_SCHEMA_VERSION, SETTINGS_STORAGE_KEY } from './persistence-keys';
import { isRecord } from './type-guards';
import { VersionedStorageService } from './versioned-storage.service';

@Injectable({ providedIn: 'root' })
export class SettingsPersistenceService {
  private readonly storage = inject(VersionedStorageService);

  load(): LocalSettings | null {
    return this.storage.read(SETTINGS_STORAGE_KEY, PERSISTENCE_SCHEMA_VERSION, isLocalSettings);
  }

  save(settings: LocalSettings): boolean {
    return this.storage.write(SETTINGS_STORAGE_KEY, PERSISTENCE_SCHEMA_VERSION, settings);
  }
}

function isLocalSettings(value: unknown): value is LocalSettings {
  return (
    isRecord(value) &&
    (value['language'] === 'zh-CN' || value['language'] === 'en-US') &&
    (value['theme'] === 'light' || value['theme'] === 'dark') &&
    typeof value['emailNotifications'] === 'boolean' &&
    typeof value['systemNotifications'] === 'boolean'
  );
}
