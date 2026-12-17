import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import {
  lucideCircleCheck,
  lucideCircleX,
  lucideInfo,
  lucideTriangleAlert,
  lucideX,
} from '@ng-icons/lucide';

import { IconButtonComponent } from '../icon-button/icon-button';

export type ToastTone = 'success' | 'info' | 'warning' | 'error';

@Component({
  selector: 'pv-toast',
  imports: [NgIcon, IconButtonComponent],
  templateUrl: './toast.html',
  styleUrl: './toast.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ToastComponent {
  readonly message = input.required<string>();
  readonly title = input<string | null>(null);
  readonly tone = input<ToastTone>('info');
  readonly actionLabel = input<string | null>(null);
  readonly dismissLabel = input('关闭通知');
  readonly action = output<void>();
  readonly dismissed = output<void>();

  protected readonly closeIcon = lucideX;
  protected readonly statusIcon = computed(() => {
    const icons: Record<ToastTone, string> = {
      success: lucideCircleCheck,
      info: lucideInfo,
      warning: lucideTriangleAlert,
      error: lucideCircleX,
    };
    return icons[this.tone()];
  });
}
