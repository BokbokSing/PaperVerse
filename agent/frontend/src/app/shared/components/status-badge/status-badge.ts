import { ChangeDetectionStrategy, Component, input } from '@angular/core';

export type StatusBadgeTone = 'idle' | 'queued' | 'working' | 'complete' | 'attention' | 'error';

@Component({
  selector: 'pv-status-badge',
  templateUrl: './status-badge.html',
  styleUrl: './status-badge.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StatusBadgeComponent {
  readonly label = input.required<string>();
  readonly tone = input<StatusBadgeTone>('idle');
  readonly animated = input(false);
}
