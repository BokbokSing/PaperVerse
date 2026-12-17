import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  output,
  viewChild,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideLogOut, lucideSettings, lucideUserRound } from '@ng-icons/lucide';

export type UserMenuAction = 'profile' | 'settings' | 'logout';

@Component({
  selector: 'pv-user-dropdown',
  imports: [NgIcon],
  templateUrl: './user-dropdown.html',
  styleUrl: './user-dropdown.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class UserDropdownComponent implements AfterViewInit {
  readonly actionSelected = output<UserMenuAction>();

  protected readonly profileIcon = lucideUserRound;
  protected readonly settingsIcon = lucideSettings;
  protected readonly logoutIcon = lucideLogOut;
  private readonly firstItem = viewChild<ElementRef<HTMLButtonElement>>('firstItem');

  ngAfterViewInit(): void {
    queueMicrotask(() => this.firstItem()?.nativeElement.focus({ preventScroll: true }));
  }
}
