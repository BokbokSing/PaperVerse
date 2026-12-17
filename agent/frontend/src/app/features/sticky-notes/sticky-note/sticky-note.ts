import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { CdkDrag, CdkDragEnd } from '@angular/cdk/drag-drop';
import { NgIcon } from '@ng-icons/core';
import { lucideCheck, lucideSparkles, lucideTrash2, lucideUndo2 } from '@ng-icons/lucide';

import { Point, StickyNote } from '../../../core/models';
import { IconButtonComponent } from '../../../shared/components';

export interface StickyNoteAction {
  readonly sessionId: string;
  readonly noteId: string;
}

export interface StickyNoteEditAction extends StickyNoteAction {
  readonly title?: string;
  readonly content: string;
}

export interface StickyNoteMoveAction extends StickyNoteAction {
  readonly position: Point;
}

interface EditingNote {
  readonly sessionId: string;
  readonly noteId: string;
  readonly originalTitle: string;
  readonly originalContent: string;
  readonly title: string;
  readonly content: string;
}

@Component({
  selector: 'pv-sticky-note',
  imports: [CdkDrag, NgIcon, IconButtonComponent],
  templateUrl: './sticky-note.html',
  styleUrl: './sticky-note.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StickyNoteComponent {
  readonly note = input.required<StickyNote>();
  readonly sessionId = input.required<string>();
  readonly boundaryElement = input.required<HTMLElement>();
  readonly isSelected = input(false);
  readonly editOnCreate = input(false);

  readonly edited = output<StickyNoteEditAction>();
  readonly moved = output<StickyNoteMoveAction>();
  readonly raised = output<StickyNoteAction>();
  readonly selected = output<StickyNoteAction>();
  readonly deleted = output<StickyNoteAction>();
  readonly suggestionApplied = output<StickyNoteAction>();
  readonly suggestionKept = output<StickyNoteAction>();
  readonly highlightFinished = output<StickyNoteAction>();

  protected readonly sparklesIcon = lucideSparkles;
  protected readonly applyIcon = lucideCheck;
  protected readonly keepIcon = lucideUndo2;
  protected readonly deleteIcon = lucideTrash2;
  protected readonly editing = signal<EditingNote | null>(null);
  private readonly editingKey = computed(() => this.editing()?.noteId ?? null);
  private readonly titleEditor = viewChild<ElementRef<HTMLInputElement>>('titleEditor');
  private readonly editor = viewChild<ElementRef<HTMLTextAreaElement>>('editor');
  private readonly content = viewChild<ElementRef<HTMLElement>>('content');
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private restoreContentFocus = false;
  private autoEditConsumedForNoteId: string | null = null;

  constructor() {
    effect(() => {
      const note = this.note();
      const editingKey = this.editingKey();
      if (
        this.editOnCreate() &&
        this.autoEditConsumedForNoteId !== note.id &&
        editingKey === null
      ) {
        this.autoEditConsumedForNoteId = note.id;
        this.beginEditing();
      }

      const activeEditor =
        note.kind === 'custom' ? this.titleEditor()?.nativeElement : this.editor()?.nativeElement;
      if (editingKey && activeEditor) {
        activeEditor.focus();
        activeEditor.select();
      } else if (!editingKey && this.restoreContentFocus) {
        const content = this.content()?.nativeElement;
        if (content) {
          this.restoreContentFocus = false;
          content.focus();
        }
      }
    });
  }

  protected dragPosition(): Point {
    return this.note().position;
  }

  protected startEditing(event: Event): void {
    event.preventDefault();
    event.stopPropagation();
    this.beginEditing();
  }

  private beginEditing(): void {
    const note = this.note();
    this.editing.set({
      sessionId: this.sessionId(),
      noteId: note.id,
      originalTitle: note.title,
      originalContent: note.content,
      title: note.title,
      content: note.content,
    });
  }

  protected updateTitleDraft(event: Event): void {
    const editing = this.editing();
    if (editing) {
      this.editing.set({ ...editing, title: (event.target as HTMLInputElement).value });
    }
  }

  protected updateDraft(event: Event): void {
    const editing = this.editing();
    if (editing) {
      this.editing.set({ ...editing, content: (event.target as HTMLTextAreaElement).value });
    }
  }

  protected finishEditing(): void {
    const editing = this.editing();
    if (!editing) {
      return;
    }
    const title = editing.title.trim();
    const content = editing.content.trim();
    this.editing.set(null);
    const isCustom = this.note().kind === 'custom';
    if (!isCustom && !content) {
      return;
    }
    if (title !== editing.originalTitle || content !== editing.originalContent) {
      this.edited.emit({
        sessionId: editing.sessionId,
        noteId: editing.noteId,
        ...(isCustom ? { title } : {}),
        content,
      });
    }
  }

  protected handleEditorKeydown(event: KeyboardEvent): void {
    if (event.key === 'Escape') {
      event.preventDefault();
      this.restoreContentFocus = true;
      this.editing.set(null);
    } else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      this.restoreContentFocus = true;
      this.finishEditing();
    }
  }

  protected handleFocusOut(): void {
    queueMicrotask(() => {
      const host = this.host.nativeElement;
      if (host.contains(host.ownerDocument.activeElement)) {
        return;
      }
      this.finishEditing();
    });
  }

  protected handleContentKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' || event.key === 'F2') {
      this.startEditing(event);
    }
  }

  protected handleDragEnd(event: CdkDragEnd): void {
    this.moved.emit({
      sessionId: this.sessionId(),
      noteId: this.note().id,
      position: event.source.getFreeDragPosition(),
    });
  }

  protected deleteNote(event: MouseEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.emitAction(this.deleted);
  }

  protected selectNote(event?: PointerEvent): void {
    if (event?.detail === 2) {
      this.startEditing(event);
      return;
    }
    this.emitAction(this.selected);
  }

  protected handleDragStarted(): void {
    this.selectNote();
    this.emitAction(this.raised);
  }

  protected emitAction(output: typeof this.raised): void {
    output.emit({ sessionId: this.sessionId(), noteId: this.note().id });
  }

  protected handleAnimationEnd(event: AnimationEvent): void {
    if (event.animationName === 'pv-note-highlight') {
      this.emitAction(this.highlightFinished);
    }
  }
}
