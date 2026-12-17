import { Injectable, inject } from '@angular/core';

import { DEFAULT_LOCAL_SETTINGS, LocalSettings } from '../../models';
import { SettingsPersistenceService } from '../../persistence/settings-persistence.service';
import { SettingsRepository } from '../../ports';
import { cloneValue } from '../../utilities/clone';

@Injectable()
export class MockSettingsRepository implements SettingsRepository {
  private readonly persistence = inject(SettingsPersistenceService);

  async load(): Promise<LocalSettings> {
    return cloneValue(this.persistence.load() ?? DEFAULT_LOCAL_SETTINGS);
  }

  async save(settings: LocalSettings): Promise<void> {
    if (!this.persistence.save(settings)) {
      throw new Error('Settings storage is unavailable.');
    }
  }
}
