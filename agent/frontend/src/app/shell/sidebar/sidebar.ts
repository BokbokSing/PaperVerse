import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  HostListener,
  computed,
  inject,
  input,
  output,
  signal,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import {
  lucideCircleCheckBig,
  lucideCirclePlus,
  lucideClock3,
  lucideLoaderCircle,
  lucideChevronDown,
  lucideChevronUp,
  lucideMenu,
  lucideSearch,
  lucideSettings,
  lucideSparkles,
} from '@ng-icons/lucide';

import { CreationSession, SessionStatus, UserProfile } from '../../core/models';
import { UserDropdownComponent, UserMenuAction } from '../user-dropdown/user-dropdown';

@Component({
  selector: 'pv-sidebar',
  imports: [NgIcon, UserDropdownComponent],
  templateUrl: './sidebar.html',
  styleUrl: './sidebar.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SidebarComponent {
  readonly sessions = input<readonly CreationSession[]>([]);
  readonly loading = input(false);
  readonly activeSessionId = input<string | null>(null);
  readonly user = input<UserProfile | null>(null);
  readonly userMenuOpen = input(false);

  readonly newProject = output<void>();
  readonly sessionSelected = output<string>();
  readonly userMenuRequested = output<HTMLElement>();
  readonly userMenuAction = output<UserMenuAction>();
  readonly userMenuDismissed = output<'escape' | 'outside'>();

  protected readonly menuIcon = lucideMenu;
  protected readonly addIcon = lucideCirclePlus;
  protected readonly searchIcon = lucideSearch;
  protected readonly userMenuIcon = computed(() =>
    this.userMenuOpen() ? lucideChevronUp : lucideChevronDown,
  );
  protected readonly query = signal('');
  protected readonly filteredSessions = computed(() => {
    const query = this.query().trim().toLocaleLowerCase('zh-CN');
    const ordered = this.sessions()
      .slice()
      .sort(
        (left, right) =>
          Date.parse(right.createdAt) - Date.parse(left.createdAt) ||
          right.id.localeCompare(left.id),
      );
    return query
      ? ordered.filter((session) =>
          session.title.toLocaleLowerCase('zh-CN').includes(query),
        )
      : ordered;
  });
  protected readonly userHandle = computed(() => {
    const domain = this.user()?.email.split('@')[1];
    return domain ? `@${domain}` : '@paperverse.com';
  });
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);

  @HostListener('document:pointerdown', ['$event'])
  protected dismissOnOutsidePointer(event: PointerEvent): void {
    if (this.userMenuOpen() && !this.elementRef.nativeElement.contains(event.target as Node)) {
      this.userMenuDismissed.emit('outside');
    }
  }

  @HostListener('document:keydown.escape')
  protected dismissOnEscape(): void {
    if (this.userMenuOpen()) {
      this.userMenuDismissed.emit('escape');
    }
  }

  protected updateQuery(event: Event): void {
    this.query.set((event.target as HTMLInputElement).value);
  }

  protected statusIcon(status: SessionStatus): string {
    switch (status) {
      case 'draft':
        return lucideSparkles;
      case 'analyzing':
        return lucideSettings;
      case 'ready':
        return lucideClock3;
      case 'in-progress':
        return lucideLoaderCircle;
      case 'complete':
        return lucideCircleCheckBig;
      case 'failed':
      case 'cancelled':
        return lucideCirclePlus;
    }
  }

  protected statusLabel(status: SessionStatus): string {
    switch (status) {
      case 'draft':
        return '待描述';
      case 'analyzing':
        return '分析中';
      case 'ready':
        return '待确认';
      case 'in-progress':
        return '制作中';
      case 'complete':
        return '已完成';
      case 'failed':
        return '失败';
      case 'cancelled':
        return '已取消';
    }
  }
}
