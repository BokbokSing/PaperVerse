import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  OnChanges,
  SimpleChanges,
  computed,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import {
  lucideArrowUp,
  lucideImage,
  lucideLoaderCircle,
  lucideMic,
  lucideSparkles,
} from '@ng-icons/lucide';

import { ChatMessage } from '../../core/models';

export type ChatPanelMode = 'empty' | 'active';

@Component({
  selector: 'pv-chat-panel',
  imports: [NgIcon],
  templateUrl: './chat-panel.html',
  styleUrl: './chat-panel.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ChatPanelComponent implements OnChanges {
  readonly mode = input<ChatPanelMode>('empty');
  readonly conversationId = input<string | null>(null);
  readonly busy = input(false);
  readonly messages = input<readonly ChatMessage[]>([]);
  readonly suggestedPrompts = input<readonly string[]>([
    '帮我做一个苹果纸模',
    '我有一张参考图，帮我分析',
    '推荐一个适合新手的项目',
  ]);

  readonly promptSelected = output<string>();
  readonly messageSubmitted = output<string>();
  readonly imageRequested = output<HTMLElement>();
  readonly voiceRequested = output<void>();

  protected readonly sparklesIcon = lucideSparkles;
  protected readonly imageIcon = lucideImage;
  protected readonly micIcon = lucideMic;
  protected readonly sendIcon = lucideArrowUp;
  protected readonly loaderIcon = lucideLoaderCircle;
  protected readonly draft = signal('');
  protected readonly canSubmit = computed(() => this.draft().trim().length > 0 && !this.busy());
  private readonly conversation = viewChild<ElementRef<HTMLElement>>('conversation');
  private readonly composer = viewChild<ElementRef<HTMLTextAreaElement>>('composer');
  private scrollRequest = 0;

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['conversationId'] && !changes['conversationId'].firstChange) {
      this.draft.set('');
    }
    if (changes['messages'] || changes['conversationId']) {
      this.requestScrollToLatest();
    }
  }

  protected updateDraft(event: Event): void {
    this.draft.set((event.target as HTMLTextAreaElement).value);
  }

  protected submit(): void {
    const text = this.draft().trim();
    if (!text || this.busy()) {
      return;
    }
    this.messageSubmitted.emit(text);
    this.draft.set('');
  }

  protected handleKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      this.submit();
    }
  }

  protected selectPrompt(prompt: string): void {
    if (!this.busy()) {
      this.promptSelected.emit(prompt);
    }
  }

  focusComposer(initialText = ''): void {
    if (initialText) {
      this.draft.set(initialText);
    }
    queueMicrotask(() => {
      const composer = this.composer()?.nativeElement;
      if (composer) {
        composer.focus({ preventScroll: true });
        composer.setSelectionRange(composer.value.length, composer.value.length);
      }
    });
  }

  private requestScrollToLatest(): void {
    const request = ++this.scrollRequest;
    queueMicrotask(() => {
      if (request === this.scrollRequest) {
        const conversation = this.conversation()?.nativeElement;
        if (conversation) {
          conversation.scrollTop = conversation.scrollHeight;
        }
      }
    });
  }
}
