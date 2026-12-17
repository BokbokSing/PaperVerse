import { TestBed } from '@angular/core/testing';

import { AgentTask, CreationSession } from '../../../core/models';
import { WorkshopStatusComponent } from './workshop-status';

const createTask = (id: string, name: string, status: AgentTask['status']): AgentTask => ({
  id,
  name,
  category: 'document',
  stage: 'structure',
  status,
  progress: status === 'complete' ? 100 : 58,
  currentTask: `${name}当前任务`,
  summary: `${name}摘要`,
  logs: [],
  scenePosition: { x: 50, y: 50 },
  animationState: status === 'working' ? 'typing' : 'idle',
  capabilities: [],
});

const createSession = (id: string, agentTasks: readonly AgentTask[]): CreationSession => ({
  id,
  title: `${id}项目`,
  status: 'analyzing',
  stage: 'structure',
  referenceImage: null,
  messages: [],
  notes: [],
  proposals: [],
  selectedProposalId: null,
  finalProposalId: null,
  agentTasks,
  suggestedPrompts: [],
  createdAt: '2026-07-19T00:00:00.000Z',
  updatedAt: '2026-07-19T00:00:00.000Z',
  origin: 'demo',
});

const primarySession = createSession('primary', [
  createTask('agent-structure', '结构生成 Agent', 'working'),
  createTask('agent-visual', '视觉分析 Agent', 'complete'),
]);
const alternateSession = createSession('alternate', [
  createTask('agent-hamster', '仓鼠结构 Agent', 'working'),
]);

describe('WorkshopStatusComponent', () => {
  it('renders the active session Agent list without fixed names or counts', () => {
    const fixture = TestBed.createComponent(WorkshopStatusComponent);
    fixture.componentRef.setInput('session', primarySession);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelectorAll('[data-agent-id]')).toHaveLength(2);
    expect(
      fixture.nativeElement
        .querySelector('[data-agent-id="agent-structure"]')
        .getAttribute('data-agent-status'),
    ).toBe('working');
    expect(fixture.nativeElement.textContent).toContain('结构生成 Agent');

    fixture.componentRef.setInput('session', alternateSession);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelectorAll('[data-agent-id]')).toHaveLength(1);
    expect(fixture.nativeElement.textContent).toContain('仓鼠结构 Agent');
  });

  it('emits the real fullscreen trigger element', () => {
    const fixture = TestBed.createComponent(WorkshopStatusComponent);
    fixture.componentRef.setInput('session', primarySession);
    const triggers: HTMLElement[] = [];
    fixture.componentInstance.fullscreenRequested.subscribe((trigger) => triggers.push(trigger));
    fixture.detectChanges();

    const button = fixture.nativeElement.querySelector(
      '[aria-label="全屏查看制作工坊"]',
    ) as HTMLButtonElement;
    button.click();
    expect(triggers).toEqual([button]);
  });

  it('links an Agent task row to its 3D work record request', () => {
    const fixture = TestBed.createComponent(WorkshopStatusComponent);
    fixture.componentRef.setInput('session', primarySession);
    const requests: { agentId: string; trigger: HTMLElement }[] = [];
    fixture.componentInstance.agentOpenRequested.subscribe((request) => requests.push(request));
    fixture.detectChanges();

    const row = fixture.nativeElement.querySelector(
      '[data-agent-id="agent-structure"]',
    ) as HTMLElement;
    row.click();

    expect(requests).toEqual([{ agentId: 'agent-structure', trigger: row }]);
  });
});
