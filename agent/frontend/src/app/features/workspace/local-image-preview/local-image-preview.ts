import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideCheck, lucideX } from '@ng-icons/lucide';

import { IconButtonComponent } from '../../../shared/components';

@Component({
  selector: 'pv-local-image-preview',
  imports: [IconButtonComponent, NgIcon],
  templateUrl: './local-image-preview.html',
  styleUrl: './local-image-preview.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LocalImagePreviewComponent {
  readonly src = input.required<string>();
  readonly fileName = input.required<string>();
  readonly fileSize = input.required<number>();
  readonly cancelled = output<void>();
  readonly confirmed = output<void>();

  protected readonly checkIcon = lucideCheck;
  protected readonly closeIcon = lucideX;

  protected formattedFileSize(): string {
    const bytes = this.fileSize();
    return bytes < 1024 * 1024
      ? `${Math.max(1, Math.round(bytes / 1024))} KiB`
      : `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
}
