import { ChangeDetectionStrategy, Component, input, output, viewChild } from '@angular/core';

import {
  ChatMessage,
  CreationSession,
  ToolNotification,
  UserProfile,
  WorkspaceTool,
} from '../../core/models';
import { ChatPanelComponent, ChatPanelMode } from '../../features/chat/chat-panel';
import { MascotGuideComponent } from '../mascot-guide/mascot-guide';
import { MascotCommand, MascotPersistentMode } from '../mascot-guide/mascot-motion';
import { SidebarComponent } from '../sidebar/sidebar';
import { ToolSwitcherComponent } from '../tool-switcher/tool-switcher';
import { UserMenuAction } from '../user-dropdown/user-dropdown';

@Component({
  selector: 'pv-app-shell',
  imports: [ChatPanelComponent, MascotGuideComponent, SidebarComponent, ToolSwitcherComponent],
  templateUrl: './app-shell.html',
  styleUrl: './app-shell.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppShellComponent {
  readonly sessions = input<readonly CreationSession[]>([]);
  readonly sessionsLoading = input(false);
  readonly activeSessionId = input<string | null>(null);
  readonly user = input<UserProfile | null>(null);
  readonly activeTool = input<WorkspaceTool>('desktop');
  readonly notifications = input.required<ToolNotification>();
  readonly mascotMessage = input('欢迎来到 Paperverse！让我们一起开始创作吧！');
  readonly mascotMode = input<MascotPersistentMode>('idle');
  readonly mascotPaused = input(false);
  readonly mascotCommand = input<MascotCommand | null>(null);
  readonly chatMode = input<ChatPanelMode>('empty');
  readonly conversationId = input<string | null>(null);
  readonly chatBusy = input(false);
  readonly messages = input<readonly ChatMessage[]>([]);
  readonly suggestedPrompts = input<readonly string[]>([]);
  readonly userMenuOpen = input(false);

  readonly newProject = output<void>();
  readonly sessionSelected = output<string>();
  readonly userMenuRequested = output<HTMLElement>();
  readonly userMenuAction = output<UserMenuAction>();
  readonly userMenuDismissed = output<'escape' | 'outside'>();
  readonly toolSelected = output<WorkspaceTool>();
  readonly promptSelected = output<string>();
  readonly messageSubmitted = output<string>();
  readonly imageRequested = output<HTMLElement>();
  readonly voiceRequested = output<void>();
  readonly mascotActivated = output<void>();

  private readonly chatPanel = viewChild(ChatPanelComponent);

  focusChatComposer(initialText = ''): void {
    this.chatPanel()?.focusComposer(initialText);
  }
}
