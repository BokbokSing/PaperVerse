import { TestBed } from '@angular/core/testing';

import { StickyNote } from '../../../core/models';
import { StickyNoteComponent } from './sticky-note';

const NOTE: StickyNote = {
  id: 'note-test-goal',
  kind: 'goal',
  title: '目标便利贴',
  content: '原始内容',
  color: 'mint',
  position: { x: 24, y: 58 },
  zIndex: 1,
  source: 'ai',
  lastUpdatedAt: '2026-07-19T00:00:00.000Z',
};

function createFixture(note: StickyNote = NOTE) {
  const fixture = TestBed.createComponent(StickyNoteComponent);
  fixture.componentRef.setInput('note', note);
  fixture.componentRef.setInput('sessionId', 'session-test');
  fixture.componentRef.setInput('boundaryElement', document.createElement('div'));
  fixture.detectChanges();
  return fixture;
}

describe('StickyNoteComponent', () => {
  it('enters edit on double click and saves trimmed content on blur', () => {
    const fixture = createFixture();
    const edited = vi.fn();
    const select = vi.spyOn(HTMLTextAreaElement.prototype, 'select');
    fixture.componentInstance.edited.subscribe(edited);

    fixture.nativeElement
      .querySelector('.sticky-note__content')
      .dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    fixture.detectChanges();
    const editor = fixture.nativeElement.querySelector('textarea') as HTMLTextAreaElement;
    editor.value = '  用户修改的内容  ';
    editor.dispatchEvent(new Event('input', { bubbles: true }));
    fixture.detectChanges();
    expect(select).toHaveBeenCalledTimes(1);
    editor.dispatchEvent(new FocusEvent('blur'));
    fixture.detectChanges();

    expect(edited).toHaveBeenCalledWith({
      sessionId: 'session-test',
      noteId: NOTE.id,
      content: '用户修改的内容',
    });
    expect(fixture.nativeElement.querySelector('textarea')).toBeNull();
  });

  it('supports keyboard editing and cancels changes with Escape', () => {
    const fixture = createFixture();
    const edited = vi.fn();
    fixture.componentInstance.edited.subscribe(edited);
    const content = fixture.nativeElement.querySelector('.sticky-note__content') as HTMLElement;
    content.focus();
    content.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    fixture.detectChanges();

    const editor = fixture.nativeElement.querySelector('textarea') as HTMLTextAreaElement;
    editor.value = '不应保存';
    editor.dispatchEvent(new Event('input', { bubbles: true }));
    editor.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    fixture.detectChanges();

    expect(edited).not.toHaveBeenCalled();
    expect(fixture.nativeElement.querySelector('textarea')).toBeNull();
    expect(document.activeElement).toBe(
      fixture.nativeElement.querySelector('.sticky-note__content'),
    );
  });

  it('emits explicit apply and keep actions for an AI suggestion', () => {
    const fixture = createFixture({
      ...NOTE,
      source: 'user',
      suggestedContent: {
        content: 'AI 新内容',
        reason: '来自新消息',
        generatedAt: '2026-07-19T00:01:00.000Z',
      },
    });
    const applied = vi.fn();
    const kept = vi.fn();
    fixture.componentInstance.suggestionApplied.subscribe(applied);
    fixture.componentInstance.suggestionKept.subscribe(kept);

    const buttons = fixture.nativeElement.querySelectorAll('footer button');
    buttons[0].click();
    buttons[1].click();

    const expected = { sessionId: 'session-test', noteId: NOTE.id };
    expect(applied).toHaveBeenCalledWith(expected);
    expect(kept).toHaveBeenCalledWith(expected);
  });

  it('exposes persistent selection and emits selection from pointer input', () => {
    const fixture = createFixture();
    const selected = vi.fn();
    fixture.componentInstance.selected.subscribe(selected);
    fixture.componentRef.setInput('isSelected', true);
    fixture.detectChanges();

    const note = fixture.nativeElement.querySelector('.sticky-note') as HTMLElement;
    note.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));

    expect(note.classList).toContain('sticky-note--selected');
    expect(selected).toHaveBeenCalledWith({ sessionId: 'session-test', noteId: NOTE.id });
  });

  it('enters edit on the second pointer press even when CDK consumes dblclick', () => {
    const fixture = createFixture();
    const note = fixture.nativeElement.querySelector('.sticky-note') as HTMLElement;

    note.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, detail: 2 }));
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('textarea')).not.toBeNull();
  });

  it('auto-edits custom title and content and exposes a delete action', async () => {
    const fixture = createFixture({
      ...NOTE,
      id: 'note-test-custom',
      kind: 'custom',
      title: '',
      content: '',
      source: 'user',
    });
    const edited = vi.fn();
    const deleted = vi.fn();
    fixture.componentInstance.edited.subscribe(edited);
    fixture.componentInstance.deleted.subscribe(deleted);
    fixture.componentRef.setInput('editOnCreate', true);
    fixture.detectChanges();

    const title = fixture.nativeElement.querySelector(
      '.sticky-note__title-editor',
    ) as HTMLInputElement;
    const editor = fixture.nativeElement.querySelector('textarea') as HTMLTextAreaElement;
    expect(title).toBe(document.activeElement);
    title.value = '  我的想法  ';
    title.dispatchEvent(new Event('input', { bubbles: true }));
    editor.value = '  暂时不让 AI 修改  ';
    editor.dispatchEvent(new Event('input', { bubbles: true }));
    const outside = document.createElement('button');
    document.body.append(outside);
    outside.focus();
    await Promise.resolve();
    fixture.detectChanges();
    outside.remove();

    expect(edited).toHaveBeenCalledWith({
      sessionId: 'session-test',
      noteId: 'note-test-custom',
      title: '我的想法',
      content: '暂时不让 AI 修改',
    });

    (
      fixture.nativeElement.querySelector('.sticky-note__delete button') as HTMLButtonElement
    ).click();
    expect(deleted).toHaveBeenCalledWith({
      sessionId: 'session-test',
      noteId: 'note-test-custom',
    });
  });
});
