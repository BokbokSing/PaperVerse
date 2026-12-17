import { TestBed } from '@angular/core/testing';

import { CreationSession } from '../../../core/models';
import { ActiveWorkspaceComponent, ProposalOpenRequest } from './active-workspace';

const SESSION: CreationSession = {
  id: 'session-test',
  title: '测试纸模',
  status: 'analyzing',
  stage: 'structure',
  referenceImage: null,
  messages: [],
  notes: [
    {
      id: 'note-test-goal',
      kind: 'goal',
      title: '目标便利贴',
      content: '这是当前会话的目标',
      color: 'mint',
      position: { x: 0, y: 0 },
      zIndex: 1,
      source: 'ai',
      lastUpdatedAt: '2026-07-19T00:00:00.000Z',
    },
  ],
  proposals: [
    {
      id: 'proposal-test-a',
      label: 'A',
      title: '测试方案A',
      activeRevisionIndex: 0,
      revisions: [
        {
          id: 'revision-test-a',
          image: '/assets/images/landing/mockup-screen-1.png',
          imageAlt: '测试方案图',
          manufacturability: 91,
          recommendedStructure: '六面结构',
          structureDetail: '折线数量适中',
          riskLabel: '低风险',
          riskDetail: '底部需要对齐',
          summary: '结构测试',
        },
      ],
    },
  ],
  selectedProposalId: 'proposal-test-a',
  finalProposalId: null,
  agentTasks: [],
  suggestedPrompts: [],
  createdAt: '2026-07-19T00:00:00.000Z',
  updatedAt: '2026-07-19T00:00:00.000Z',
  origin: 'demo',
};

describe('ActiveWorkspaceComponent', () => {
  it('renders session-owned notes and proposals and emits ticket actions', () => {
    const fixture = TestBed.createComponent(ActiveWorkspaceComponent);
    fixture.componentRef.setInput('session', SESSION);
    fixture.detectChanges();

    const selected: ProposalOpenRequest[] = [];
    const refreshed: string[] = [];
    fixture.componentInstance.proposalSelected.subscribe((request) => selected.push(request));
    fixture.componentInstance.proposalRefreshRequested.subscribe((id) => refreshed.push(id));

    expect(fixture.nativeElement.querySelector('.active-workspace').dataset.sessionId).toBe(
      'session-test',
    );
    expect(fixture.nativeElement.querySelector('.active-workspace').dataset.sessionStage).toBe(
      'structure',
    );
    expect(fixture.nativeElement.querySelector('.sticky-note p').textContent).toContain('当前会话');
    expect(fixture.nativeElement.querySelector('.proposal').textContent).toContain('91%');
    expect(fixture.nativeElement.querySelector('.notes__header h2').textContent).toBe('创作摘要');

    const proposalButton = fixture.nativeElement.querySelector(
      '.proposal__select',
    ) as HTMLButtonElement;
    proposalButton.click();
    (fixture.nativeElement.querySelector('.proposal header button') as HTMLButtonElement).click();
    expect(selected).toEqual([{ proposalId: 'proposal-test-a', trigger: proposalButton }]);
    expect(refreshed).toEqual(['proposal-test-a']);
  });

  it('renders a blank-session workspace without inventing shared project context', () => {
    const fixture = TestBed.createComponent(ActiveWorkspaceComponent);
    fixture.componentRef.setInput('session', {
      ...SESSION,
      id: 'session-blank',
      title: '未命名纸模',
      messages: [
        {
          id: 'message-welcome',
          role: 'assistant',
          content: '这次想把什么想法折成纸模？',
          status: 'complete',
          createdAt: '2026-07-19T00:00:00.000Z',
        },
      ],
      notes: [],
      proposals: [],
    });
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('.active-workspace__blank').textContent).toContain(
      '想把什么想法折成纸模',
    );
    expect(fixture.nativeElement.querySelector('.sticky-note')).toBeNull();
  });

  it('shows live backend task progress instead of a stale first message', () => {
    const fixture = TestBed.createComponent(ActiveWorkspaceComponent);
    fixture.componentRef.setInput('session', {
      ...SESSION,
      id: 'run-live',
      backendRunId: 'run-live',
      backendStatus: 'running',
      messages: [
        {
          id: 'stale-status',
          role: 'assistant',
          content: '制作中 · 理解制作目标',
          status: 'complete',
          createdAt: '2026-07-19T00:00:00.000Z',
        },
      ],
      notes: [],
      proposals: [],
      agentTasks: [
        {
          id: 'shape-job',
          name: '生成三维形状',
          category: 'making',
          stage: 'structure',
          status: 'working',
          progress: 42,
          currentTask: '制作中 · 42%',
          summary: '生成三维形状',
          logs: [],
          animationState: 'crafting',
          capabilities: [],
        },
      ],
    });
    fixture.detectChanges();

    const blank = fixture.nativeElement.querySelector('.active-workspace__blank');
    expect(blank.textContent).toContain('当前步骤：生成三维形状 · 42%');
    expect(blank.textContent).not.toContain('制作中 · 理解制作目标');

    fixture.componentRef.setInput('session', {
      ...fixture.componentRef.instance.session(),
      agentTasks: [],
      coordination: {
        state: 'working',
        title: '多 Agent 规划中',
        summary: '正在生成计划',
        updatedAt: '2026-07-19T00:00:00.000Z',
        round: 1,
        messageCount: 0,
        toolCallCount: 0,
        apiCallCount: 1,
        noProgressSeconds: 0,
        artifactCount: 1,
        events: [],
      },
    });
    fixture.detectChanges();
    expect(blank.textContent).toContain('多 Agent 团队正在分析制作目标并生成可执行计划');

    fixture.componentRef.setInput('session', {
      ...fixture.componentRef.instance.session(),
      backendStatus: 'awaiting_approval',
    });
    fixture.detectChanges();
    expect(blank.textContent).toContain('全部制作步骤和质量检查已完成，等待你批准');
  });

  it('keeps one note selected and clears selection from blank board space', () => {
    const fixture = TestBed.createComponent(ActiveWorkspaceComponent);
    fixture.componentRef.setInput('session', SESSION);
    fixture.detectChanges();
    const note = fixture.nativeElement.querySelector('.sticky-note') as HTMLElement;
    const board = fixture.nativeElement.querySelector('.notes__grid') as HTMLElement;

    note.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    fixture.detectChanges();
    expect(note.classList).toContain('sticky-note--selected');

    board.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    fixture.detectChanges();
    expect(note.classList).not.toContain('sticky-note--selected');
  });

  it('requests a new custom note from the summary header', () => {
    const fixture = TestBed.createComponent(ActiveWorkspaceComponent);
    fixture.componentRef.setInput('session', SESSION);
    fixture.detectChanges();
    const requested = vi.fn();
    fixture.componentInstance.noteAddRequested.subscribe(requested);

    (
      fixture.nativeElement.querySelector('[aria-label="添加空白便利贴"]') as HTMLButtonElement
    ).click();

    expect(requested).toHaveBeenCalledWith('session-test');
  });
});
