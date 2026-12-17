import { TestBed } from '@angular/core/testing';

import { AppComponent } from './app';
import { provideMockAdapters } from './core/adapters/mock/mock-adapter.providers';
import { WorkspaceStore } from './core/state/workspace.store';

describe('AppComponent', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [provideMockAdapters()],
    }).compileComponents();
  });

  it('creates the application', () => {
    const fixture = TestBed.createComponent(AppComponent);

    expect(fixture.componentInstance).toBeTruthy();
  });

  it('renders Landing before any workspace data is loaded', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('main')?.getAttribute('aria-label')).toBe(
      'Paperverse',
    );
    expect(fixture.nativeElement.querySelector('h1')?.textContent).toContain('Paperverse');
    expect(TestBed.inject(WorkspaceStore).sessions()).toEqual([]);
  });

  it('loads creation history while keeping the new-project form ready', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();

    (fixture.nativeElement.querySelector('.landing__brand > button') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelectorAll('.sidebar__record')).toHaveLength(3);
    expect(fixture.nativeElement.querySelector('.empty-workspace')).toBeTruthy();

    const goal = fixture.nativeElement.querySelector(
      '[aria-label="制作目标与物体描述"]',
    ) as HTMLTextAreaElement;
    goal.value = '制作一个香蕉纸模';
    goal.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    (
      fixture.nativeElement.querySelector('.empty-workspace__blank > button') as HTMLButtonElement
    ).click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(TestBed.inject(WorkspaceStore).sessions()).toHaveLength(4);
    expect(fixture.nativeElement.querySelectorAll('.sidebar__record')).toHaveLength(4);
    expect(fixture.nativeElement.querySelector('.chat__conversation')?.textContent).toContain(
      '制作一个香蕉纸模',
    );
  });

  it('switches the full session context and returns to the desktop from another tool', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    (fixture.nativeElement.querySelector('.landing__brand > button') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();
    const store = TestBed.inject(WorkspaceStore);
    await store.loadDemoWorkspace();
    fixture.detectChanges();
    const appleRecord = [...fixture.nativeElement.querySelectorAll('.sidebar__record')].find(
      (button: HTMLElement) => button.textContent?.includes('苹果'),
    ) as HTMLButtonElement;
    appleRecord.click();
    await fixture.whenStable();
    fixture.detectChanges();

    const tabletButton = [
      ...fixture.nativeElement.querySelectorAll('pv-tool-switcher button'),
    ].find((button: HTMLElement) => button.textContent?.includes('平板电脑')) as HTMLButtonElement;
    tabletButton.click();
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('pv-workshop-status')).toBeTruthy();
    expect(fixture.nativeElement.querySelectorAll('[data-agent-id]')).toHaveLength(7);

    const hamsterRecord = [...fixture.nativeElement.querySelectorAll('.sidebar__record')].find(
      (button: HTMLElement) => button.textContent?.includes('仓鼠'),
    ) as HTMLButtonElement;
    hamsterRecord.click();
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('.active-workspace')?.dataset.sessionId).toBe(
      'session-hamster-keepsake',
    );
    expect(fixture.nativeElement.querySelector('.sticky-note p')?.textContent).toContain('仓鼠');
    expect(fixture.nativeElement.querySelector('.chat__conversation')?.textContent).toContain(
      '圆滚滚的仓鼠',
    );
    expect(hamsterRecord.getAttribute('aria-current')).toBe('page');
  });

  it('creates a newest-first blank session with a proactive assistant question', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    const store = TestBed.inject(WorkspaceStore);
    fixture.detectChanges();
    (fixture.nativeElement.querySelector('.landing__brand > button') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();
    await store.loadDemoWorkspace();
    fixture.detectChanges();

    (fixture.nativeElement.querySelector('[aria-label="新建项目"]') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();

    expect(store.sessions()).toHaveLength(4);
    expect(store.sessions()[0].status).toBe('draft');
    expect(fixture.nativeElement.querySelector('.empty-workspace')?.dataset.emptyMode).toBe(
      'project',
    );
    expect(fixture.nativeElement.querySelector('.empty-workspace')?.textContent).toContain(
      '开始这个纸模项目',
    );
    expect(fixture.nativeElement.querySelector('.chat__conversation')?.textContent).toContain(
      '想把什么想法折成纸模',
    );
  });

  it('uses Xiaobai as an accessible chat shortcut and enters thinking with the chat stream', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    (fixture.nativeElement.querySelector('.landing__brand > button') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();

    const mascot = fixture.nativeElement.querySelector('.mascot__character') as HTMLButtonElement;
    expect(mascot.getAttribute('aria-label')).toContain('纸模小白');
    mascot.click();
    await new Promise((resolve) => setTimeout(resolve, 30));
    fixture.detectChanges();
    expect(document.activeElement).toBe(
      fixture.nativeElement.querySelector('[aria-label="给 AI 创作助手发送消息"]'),
    );

    const goal = fixture.nativeElement.querySelector(
      '[aria-label="制作目标与物体描述"]',
    ) as HTMLTextAreaElement;
    goal.value = '叶片再简化';
    goal.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    (
      fixture.nativeElement.querySelector('.empty-workspace__blank > button') as HTMLButtonElement
    ).click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    fixture.detectChanges();

    expect(TestBed.inject(WorkspaceStore).activeChatBusy()).toBe(true);
    expect(fixture.nativeElement.querySelector('[data-message-status="thinking"]')).toBeTruthy();
  });
});
