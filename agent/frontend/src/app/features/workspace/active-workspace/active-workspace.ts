import { ChangeDetectionStrategy, Component, effect, input, output, signal } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import {
  lucideBox,
  lucidePlus,
  lucideRefreshCw,
  lucideSquareCheckBig,
  lucideTriangleAlert,
} from '@ng-icons/lucide';

import { CreationSession, Proposal, ProposalRevision } from '../../../core/models';
import { runStatusLabel } from '../../../core/adapters/product-bff/product-bff.mapper';
import {
  StickyNoteAction,
  StickyNoteComponent,
  StickyNoteEditAction,
  StickyNoteMoveAction,
} from '../../sticky-notes/sticky-note/sticky-note';
import { IconButtonComponent, ProgressBarComponent } from '../../../shared/components';

export interface ProposalOpenRequest {
  readonly proposalId: string;
  readonly trigger: HTMLElement;
}

@Component({
  selector: 'pv-active-workspace',
  imports: [NgIcon, IconButtonComponent, ProgressBarComponent, StickyNoteComponent],
  templateUrl: './active-workspace.html',
  styleUrl: './active-workspace.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ActiveWorkspaceComponent {
  readonly session = input.required<CreationSession>();

  readonly proposalSelected = output<ProposalOpenRequest>();
  readonly proposalRefreshRequested = output<string>();
  readonly noteEdited = output<StickyNoteEditAction>();
  readonly noteMoved = output<StickyNoteMoveAction>();
  readonly noteRaised = output<StickyNoteAction>();
  readonly noteAddRequested = output<string>();
  readonly noteDeleteRequested = output<StickyNoteAction>();
  readonly noteLimitReached = output<void>();
  readonly noteSuggestionApplied = output<StickyNoteAction>();
  readonly noteSuggestionKept = output<StickyNoteAction>();
  readonly noteHighlightFinished = output<StickyNoteAction>();

  protected readonly selectedNoteId = signal<string | null>(null);
  protected readonly autoEditNoteId = signal<string | null>(null);

  protected readonly feasibilityIcon = lucideSquareCheckBig;
  protected readonly structureIcon = lucideBox;
  protected readonly warningIcon = lucideTriangleAlert;
  protected readonly refreshIcon = lucideRefreshCw;
  protected readonly addIcon = lucidePlus;
  protected readonly statusLabel = runStatusLabel;
  private currentSessionId: string | null = null;
  private knownNoteIds = new Set<string>();
  private awaitingNewNote = false;

  constructor() {
    effect(() => {
      const sessionId = this.session().id;
      if (sessionId !== this.currentSessionId) {
        this.currentSessionId = sessionId;
        this.selectedNoteId.set(null);
        this.autoEditNoteId.set(null);
        this.knownNoteIds = new Set(this.session().notes.map((note) => note.id));
        this.awaitingNewNote = false;
        return;
      }

      const notes = this.session().notes;
      if (this.awaitingNewNote) {
        const addedNote = notes.find(
          (note) => note.kind === 'custom' && !this.knownNoteIds.has(note.id),
        );
        if (addedNote) {
          this.selectedNoteId.set(addedNote.id);
          this.autoEditNoteId.set(addedNote.id);
          this.awaitingNewNote = false;
        }
      }
      this.knownNoteIds = new Set(notes.map((note) => note.id));
      if (this.autoEditNoteId() && !notes.some((note) => note.id === this.autoEditNoteId())) {
        this.autoEditNoteId.set(null);
      }
    });
  }

  protected activeRevision(proposal: Proposal): ProposalRevision {
    return proposal.revisions[proposal.activeRevisionIndex] ?? proposal.revisions[0];
  }

  protected productionSummary(session: CreationSession): string {
    if (session.backendStatus === 'awaiting_approval') {
      return '全部制作步骤和质量检查已完成，等待你批准。';
    }
    if (session.backendStatus === 'awaiting_human_review') {
      return '制作需要你的处理，请在平板电脑中查看诊断和可选操作。';
    }
    if (session.backendStatus === 'completed' || session.backendStatus === 'succeeded') {
      return '制作已完成，模型、展开图和组装说明已放入作品纸箱。';
    }
    if (session.backendStatus === 'failed' || session.backendStatus === 'cancelled') {
      const blockedTask = session.agentTasks.find((task) => task.status === 'blocked');
      return blockedTask
        ? `${blockedTask.name}未完成：${blockedTask.currentTask}`
        : `制作已停止：${runStatusLabel(session.backendStatus)}`;
    }
    const activeTask = session.agentTasks.find((task) => task.status === 'working');
    if (activeTask) {
      return `当前步骤：${activeTask.name} · ${activeTask.progress}%`;
    }
    if (session.coordination?.state === 'working') {
      return '多 Agent 团队正在分析制作目标并生成可执行计划。';
    }
    const completedCount = session.agentTasks.filter((task) => task.status === 'complete').length;
    if (session.agentTasks.length > 0) {
      return `已完成 ${completedCount}/${session.agentTasks.length} 个制作任务，正在等待下一步骤。`;
    }
    return '正在分析制作目标并生成安全的执行计划。';
  }

  protected openProposal(proposalId: string, event: MouseEvent): void {
    this.proposalSelected.emit({ proposalId, trigger: event.currentTarget as HTMLElement });
  }

  protected selectNote(action: StickyNoteAction): void {
    if (action.sessionId === this.session().id) {
      this.selectedNoteId.set(action.noteId);
      if (this.autoEditNoteId() !== action.noteId) {
        this.autoEditNoteId.set(null);
      }
    }
  }

  protected requestAddNote(): void {
    if (this.session().notes.length >= 12) {
      this.noteLimitReached.emit();
      return;
    }
    this.awaitingNewNote = true;
    this.noteAddRequested.emit(this.session().id);
  }

  protected requestDeleteNote(action: StickyNoteAction): void {
    if (this.selectedNoteId() === action.noteId) {
      this.selectedNoteId.set(null);
    }
    this.noteDeleteRequested.emit(action);
  }

  protected clearNoteSelection(event: PointerEvent): void {
    if (event.target === event.currentTarget) {
      this.selectedNoteId.set(null);
    }
  }
}
