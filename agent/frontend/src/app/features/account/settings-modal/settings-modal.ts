import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideLockKeyhole, lucideSave, lucideX } from '@ng-icons/lucide';

import { LocalSettings } from '../../../core/models';
import {
  IconButtonComponent,
  SegmentedControlComponent,
  SegmentedControlOption,
  ToggleComponent,
} from '../../../shared/components';

const THEME_OPTIONS: readonly SegmentedControlOption[] = [
  { value: 'light', label: '浅色 Light' },
  { value: 'dark', label: '深色 Dark' },
];

@Component({
  selector: 'pv-settings-modal',
  imports: [IconButtonComponent, NgIcon, SegmentedControlComponent, ToggleComponent],
  templateUrl: './settings-modal.html',
  styleUrl: './settings-modal.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SettingsModalComponent {
  readonly settings = input.required<LocalSettings>();
  readonly saving = input(false);
  readonly dirty = input(false);
  readonly error = input<string | null>(null);

  readonly patchRequested = output<Partial<LocalSettings>>();
  readonly saveRequested = output<void>();
  readonly cancelRequested = output<void>();
  readonly closeRequested = output<void>();
  readonly passwordRequested = output<void>();

  protected readonly themeOptions = THEME_OPTIONS;
  protected readonly closeIcon = lucideX;
  protected readonly lockIcon = lucideLockKeyhole;
  protected readonly saveIcon = lucideSave;

  protected selectLanguage(event: Event): void {
    const language = (event.target as HTMLSelectElement).value;
    if (language === 'zh-CN' || language === 'en-US') {
      this.patchRequested.emit({ language });
    }
  }

  protected selectTheme(value: string): void {
    if (value === 'light' || value === 'dark') {
      this.patchRequested.emit({ theme: value });
    }
  }
}
