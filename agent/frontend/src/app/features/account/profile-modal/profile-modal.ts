import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucidePencil, lucideX } from '@ng-icons/lucide';

import { UserProfile } from '../../../core/models';
import { IconButtonComponent } from '../../../shared/components';

@Component({
  selector: 'pv-profile-modal',
  imports: [IconButtonComponent, NgIcon],
  templateUrl: './profile-modal.html',
  styleUrl: './profile-modal.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ProfileModalComponent {
  readonly user = input.required<UserProfile>();
  readonly closeRequested = output<void>();
  readonly editRequested = output<void>();

  protected readonly closeIcon = lucideX;
  protected readonly editIcon = lucidePencil;
}
