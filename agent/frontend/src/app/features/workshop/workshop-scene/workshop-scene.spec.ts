import { TestBed } from '@angular/core/testing';

import { AgentTask, CreationSession } from '../../../core/models';
import { WorkshopSceneComponent } from './workshop-scene';

function task(
  id: string,
  name: string,
  stage: AgentTask['stage'],
  status: AgentTask['status'],
  progress: number,
  x: number,
  y: number,
): AgentTask {
  return {
    id,
    name,
    category: 'document',
    stage,
    status,
    progress,
    currentTask: `${name}当前任务`,
    summary: `${name}摘要`,
    logs: [],
    scenePosition: { x, y },
    animationState: status === 'working' ? 'typing' : 'idle',
    capabilities: [],
  };
}

const beforeConfirmation: CreationSession = {
  id: 'scene-session',
  title: '苹果纸模',
  status: 'analyzing',
  stage: 'structure',
  referenceImage: null,
  messages: [],
  notes: [],
  proposals: [],
  selectedProposalId: null,
  finalProposalId: null,
  agentTasks: [
    task('intent-agent', '意图 Agent', 'intent', 'complete', 100, 18, 26),
    task('vision-agent', '视觉 Agent', 'vision', 'complete', 100, 38, 28),
    task('structure-agent', '结构 Agent', 'structure', 'working', 58, 58, 31),
    task('unfold-agent', '展开 Agent', 'unfold', 'waiting', 0, 75, 34),
  ],
  suggestedPrompts: [],
  createdAt: '2026-07-19T00:00:00.000Z',
  updatedAt: '2026-07-19T00:00:00.000Z',
  origin: 'demo',
};

const afterConfirmation: CreationSession = {
  ...beforeConfirmation,
  status: 'in-progress',
  stage: 'unfold',
  finalProposalId: 'proposal-b',
  agentTasks: beforeConfirmation.agentTasks.map((agentTask) =>
    agentTask.stage === 'structure'
      ? { ...agentTask, status: 'complete', progress: 100, animationState: 'idle' }
      : agentTask.stage === 'unfold'
        ? { ...agentTask, status: 'working', progress: 24, animationState: 'typing' }
        : agentTask,
  ),
};

describe('WorkshopSceneComponent', () => {
  it('renders accessible Agent controls and opens the selected work record', () => {
    const fixture = TestBed.createComponent(WorkshopSceneComponent);
    fixture.componentRef.setInput('session', beforeConfirmation);
    fixture.detectChanges();

    const controls = fixture.nativeElement.querySelectorAll('[data-scene-agent-control]');
    expect(controls).toHaveLength(4);
    const sceneView = fixture.nativeElement.querySelector('.workshop-3d');
    expect(sceneView.dataset.renderState).toBe('unavailable');
    expect(sceneView.dataset.visualStyle).toBe('arctic-dark');
    expect(sceneView.querySelector('img')).toBeNull();
    expect(sceneView.textContent).toContain('3D 工坊暂不可用');
    const structureAgent = fixture.nativeElement.querySelector(
      '[data-scene-agent-control="structure-agent"]',
    ) as HTMLButtonElement;
    expect(structureAgent.getAttribute('aria-label')).toContain('聚焦 结构 Agent');
    expect(fixture.nativeElement.querySelector('.workshop-scene__agent')).toBeNull();

    structureAgent.click();
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('pv-agent-work-record')).toBeTruthy();
    expect(fixture.nativeElement.textContent).toContain('结构 Agent');
  });

  it('derives the workflow and current task before and after confirmation', () => {
    const fixture = TestBed.createComponent(WorkshopSceneComponent);
    fixture.componentRef.setInput('session', beforeConfirmation);
    fixture.detectChanges();

    const step = (stage: string): Element =>
      fixture.nativeElement.querySelector(`[data-workflow-step="${stage}"]`);
    expect(step('intent').getAttribute('data-workflow-state')).toBe('complete');
    expect(step('structure').getAttribute('data-workflow-state')).toBe('active');
    expect(step('structure').getAttribute('data-workflow-progress')).toBe('58');
    expect(step('unfold').getAttribute('data-workflow-state')).toBe('pending');

    fixture.componentRef.setInput('session', afterConfirmation);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('.workshop-scene').dataset.workflowStage).toBe(
      'unfold',
    );
    expect(step('structure').getAttribute('data-workflow-state')).toBe('complete');
    expect(step('unfold').getAttribute('data-workflow-state')).toBe('active');
    expect(step('unfold').getAttribute('data-workflow-progress')).toBe('24');
    expect(fixture.nativeElement.textContent).toContain('展开 Agent当前任务');

    fixture.componentRef.setInput('session', {
      ...afterConfirmation,
      status: 'complete',
      agentTasks: afterConfirmation.agentTasks.map((agentTask) =>
        agentTask.stage === 'unfold'
          ? { ...agentTask, status: 'complete', progress: 100, animationState: 'idle' }
          : agentTask,
      ),
    });
    fixture.detectChanges();
    expect(step('unfold').getAttribute('data-workflow-state')).toBe('complete');
    expect(fixture.nativeElement.textContent).toContain('工坊状态 · 已完成');
  });

  it('consumes the initial Agent selection once so its record can be closed', () => {
    const fixture = TestBed.createComponent(WorkshopSceneComponent);
    fixture.componentRef.setInput('session', beforeConfirmation);
    fixture.componentRef.setInput('initialAgentId', 'structure-agent');
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('pv-agent-work-record')).toBeTruthy();
    fixture.nativeElement.querySelector('[aria-label="关闭 Agent 工作记录"]').click();
    fixture.detectChanges();
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('pv-agent-work-record')).toBeNull();
  });

  it('emits close from the familiar close control', () => {
    const fixture = TestBed.createComponent(WorkshopSceneComponent);
    fixture.componentRef.setInput('session', beforeConfirmation);
    let closeCount = 0;
    fixture.componentInstance.closeRequested.subscribe(() => closeCount++);
    fixture.detectChanges();

    fixture.nativeElement.querySelector('[aria-label="关闭全屏 Agent 工坊"]').click();
    expect(closeCount).toBe(1);
  });
});
