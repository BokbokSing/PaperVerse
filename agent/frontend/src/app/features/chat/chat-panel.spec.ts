import { TestBed } from '@angular/core/testing';

import { ChatPanelComponent } from './chat-panel';

describe('ChatPanelComponent', () => {
  it('keeps send disabled for empty text and emits a trimmed message', () => {
    const fixture = TestBed.createComponent(ChatPanelComponent);
    const submitted = vi.fn();
    fixture.componentInstance.messageSubmitted.subscribe(submitted);
    fixture.detectChanges();

    const element: HTMLElement = fixture.nativeElement;
    const textarea = element.querySelector('textarea') as HTMLTextAreaElement;
    const send = element.querySelector('.chat__send') as HTMLButtonElement;
    expect(send.disabled).toBe(true);

    textarea.value = '  做一个苹果  ';
    textarea.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    send.click();
    fixture.detectChanges();

    expect(submitted).toHaveBeenCalledWith('做一个苹果');
    expect(textarea.value).toBe('');
  });

  it('blocks repeated sends while busy and resets the draft when the session changes', () => {
    const fixture = TestBed.createComponent(ChatPanelComponent);
    const submitted = vi.fn();
    fixture.componentInstance.messageSubmitted.subscribe(submitted);
    fixture.componentRef.setInput('conversationId', 'session-a');
    fixture.detectChanges();

    const textarea = fixture.nativeElement.querySelector('textarea') as HTMLTextAreaElement;
    textarea.value = '材料换成厚纸';
    textarea.dispatchEvent(new Event('input'));
    fixture.componentRef.setInput('busy', true);
    fixture.detectChanges();
    expect((fixture.nativeElement.querySelector('.chat__send') as HTMLButtonElement).disabled).toBe(
      true,
    );

    textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(submitted).not.toHaveBeenCalled();

    fixture.componentRef.setInput('conversationId', 'session-b');
    fixture.detectChanges();
    expect(textarea.value).toBe('');
  });

  it('renders explicit thinking and streaming states', () => {
    const fixture = TestBed.createComponent(ChatPanelComponent);
    fixture.componentRef.setInput('mode', 'active');
    fixture.componentRef.setInput('busy', true);
    fixture.componentRef.setInput('messages', [
      {
        id: 'message-thinking',
        role: 'assistant',
        content: '正在整理需求',
        status: 'thinking',
        createdAt: '2026-07-19T00:00:00.000Z',
      },
      {
        id: 'message-streaming',
        role: 'assistant',
        content: '已更新材料',
        status: 'streaming',
        createdAt: '2026-07-19T00:00:01.000Z',
      },
    ]);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('.chat__loader')).toBeTruthy();
    expect(fixture.nativeElement.querySelector('.chat__cursor')).toBeTruthy();
    expect(
      fixture.nativeElement.querySelector('.chat__conversation').getAttribute('aria-busy'),
    ).toBe('true');
  });
});
