import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideCheck, lucideRotateCcw, lucideX } from '@ng-icons/lucide';

import {
  AgentTask,
  AgentWorkRecord,
  CreationSession,
  SessionStatus,
  WorkflowStage,
} from '../../../core/models';
import { AGENT_WORK_RECORD_GATEWAY } from '../../../core/ports';
import { IconButtonComponent } from '../../../shared/components';
import { AgentWorkRecordComponent } from '../agent-work-record/agent-work-record';
import {
  Workshop3dSceneComponent,
  WorkshopAgentActivation,
} from '../workshop-3d-scene/workshop-3d-scene';

type WorkflowDisplayState = 'complete' | 'active' | 'pending' | 'blocked';

interface WorkflowStepDefinition {
  readonly stage: WorkflowStage;
  readonly label: string;
  readonly englishLabel: string;
}

interface WorkflowStep extends WorkflowStepDefinition {
  readonly state: WorkflowDisplayState;
  readonly progress: number;
}

const WORKFLOW_STEPS: readonly WorkflowStepDefinition[] = [
  { stage: 'intent', label: '意图', englishLabel: 'Intent' },
  { stage: 'vision', label: '视觉', englishLabel: 'Vision' },
  { stage: 'structure', label: '结构', englishLabel: 'Structure' },
  { stage: 'unfold', label: '展开', englishLabel: 'Unfold' },
  { stage: 'texture', label: '纹理', englishLabel: 'Texture' },
  { stage: 'quality', label: '评审', englishLabel: 'Critic' },
  { stage: 'assembly', label: '指引', englishLabel: 'Guide' },
];

@Component({
  selector: 'pv-workshop-scene',
  imports: [AgentWorkRecordComponent, IconButtonComponent, NgIcon, Workshop3dSceneComponent],
  templateUrl: './workshop-scene.html',
  styleUrl: './workshop-scene.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class WorkshopSceneComponent {
  readonly session = input.required<CreationSession>();
  readonly initialAgentId = input<string | null>(null);
  readonly closeRequested = output<void>();

  protected readonly closeIcon = lucideX;
  protected readonly checkIcon = lucideCheck;
  protected readonly resetIcon = lucideRotateCcw;
  protected readonly selectedAgentId = signal<string | null>(null);
  protected readonly selectedAgent = computed<AgentTask | null>(() => {
    const selectedAgentId = this.selectedAgentId();
    return this.session().agentTasks.find((task) => task.id === selectedAgentId) ?? null;
  });
  protected readonly workRecord = signal<AgentWorkRecord | null>(null);
  protected readonly workRecordLoading = signal(false);
  protected readonly workRecordError = signal<string | null>(null);
  protected readonly stageLabel = computed(() => this.labelForStage(this.session().stage));
  protected readonly sceneStatusLabel = computed(() => {
    const session = this.session();
    if (session.backendStatus === 'awaiting_approval') return '等待批准';
    if (session.backendStatus === 'awaiting_human_review') return '需要处理';
    return this.labelForStatus(session.status);
  });
  protected readonly currentTask = computed(() => {
    const session = this.session();
    return (
      session.agentTasks.find((task) => task.status === 'working') ??
      session.agentTasks.find((task) => task.stage === session.stage) ??
      null
    );
  });
  protected readonly currentTaskLabel = computed(() => {
    const session = this.session();
    const activeTask = this.currentTask();
    if (activeTask) return activeTask.currentTask;
    if (session.backendStatus === 'awaiting_approval') return '全部制作步骤已完成，等待你的批准。';
    if (session.backendStatus === 'awaiting_human_review') return '自动检查已完成，需要你确认处理方式。';
    if (session.status === 'complete') return '制作与打包已全部完成。';
    return '正在等待下一个制作节点。';
  });
  protected readonly workflowSteps = computed<readonly WorkflowStep[]>(() => {
    const session = this.session();
    const currentIndex = WORKFLOW_STEPS.findIndex((step) => step.stage === session.stage);

    return WORKFLOW_STEPS.map((step, index) => {
      const tasks = session.agentTasks.filter((task) => task.stage === step.stage);
      const progress = tasks.length
        ? Math.round(tasks.reduce((total, task) => total + task.progress, 0) / tasks.length)
        : index < currentIndex
          ? 100
          : 0;
      let state: WorkflowDisplayState = 'pending';
      if (tasks.some((task) => task.status === 'blocked')) {
        state = 'blocked';
      } else if (tasks.some((task) => task.status === 'working')) {
        state = 'active';
      } else if (tasks.length && tasks.every((task) => task.status === 'complete')) {
        state = 'complete';
      } else if (index === currentIndex) {
        state = 'active';
      } else if (index < currentIndex) {
        state = 'complete';
      }

      return { ...step, state, progress };
    });
  });
  private readonly scene3d = viewChild(Workshop3dSceneComponent);
  private readonly workRecordGateway = inject(AGENT_WORK_RECORD_GATEWAY, { optional: true });
  private readonly recordCache = new Map<string, AgentWorkRecord | null>();
  private recordRequestVersion = 0;
  private appliedInitialAgentKey: string | null = null;
  private recordTrigger: HTMLElement | null = null;

  constructor() {
    effect(() => {
      const initialAgentId = this.initialAgentId();
      const selectedAgentId = this.selectedAgentId();
      const session = this.session();
      const tasks = session.agentTasks;
      if (selectedAgentId && !tasks.some((task) => task.id === selectedAgentId)) {
        this.closeAgentRecord(false);
        return;
      }
      const initialAgentKey = initialAgentId ? `${session.id}:${initialAgentId}` : null;
      if (!initialAgentId) {
        this.appliedInitialAgentKey = null;
      } else if (initialAgentKey !== this.appliedInitialAgentKey) {
        this.appliedInitialAgentKey = initialAgentKey;
        this.recordTrigger = null;
        void this.selectAgent(initialAgentId);
      }
    });
  }

  protected openAgent(request: WorkshopAgentActivation): void {
    this.recordTrigger = request.trigger;
    void this.selectAgent(request.agentId);
  }

  protected closeAgentRecord(restoreFocus = true): void {
    const selectedAgentId = this.selectedAgentId();
    const trigger = this.recordTrigger;
    this.recordRequestVersion += 1;
    this.selectedAgentId.set(null);
    this.workRecord.set(null);
    this.workRecordLoading.set(false);
    this.workRecordError.set(null);
    this.recordTrigger = null;
    if (restoreFocus && selectedAgentId) {
      queueMicrotask(() => {
        if (trigger?.isConnected) {
          trigger.focus();
        } else {
          this.scene3d()?.focusAgentControl(selectedAgentId);
        }
      });
    }
  }

  protected retryAgentRecord(): void {
    const agentId = this.selectedAgentId();
    if (agentId) {
      const cacheKey = `${this.session().id}:${agentId}`;
      this.recordCache.delete(cacheKey);
      void this.loadAgentRecord(agentId);
    }
  }

  protected resetSceneView(): void {
    this.closeAgentRecord(false);
    this.scene3d()?.resetView();
  }

  private async selectAgent(agentId: string): Promise<void> {
    if (!this.session().agentTasks.some((task) => task.id === agentId)) {
      return;
    }
    this.selectedAgentId.set(agentId);
    await this.loadAgentRecord(agentId);
  }

  private async loadAgentRecord(agentId: string): Promise<void> {
    const sessionId = this.session().backendRunId ?? this.session().id;
    const cacheKey = `${sessionId}:${agentId}`;
    if (this.recordCache.has(cacheKey)) {
      this.workRecord.set(this.recordCache.get(cacheKey) ?? null);
      this.workRecordLoading.set(false);
      this.workRecordError.set(null);
      return;
    }
    if (!this.workRecordGateway) {
      this.workRecord.set(null);
      this.workRecordLoading.set(false);
      return;
    }

    const requestVersion = ++this.recordRequestVersion;
    this.workRecord.set(null);
    this.workRecordError.set(null);
    this.workRecordLoading.set(true);
    try {
      const record = await this.workRecordGateway.getRecord(sessionId, agentId);
      if (requestVersion !== this.recordRequestVersion || this.selectedAgentId() !== agentId) {
        return;
      }
      this.recordCache.set(cacheKey, record);
      this.workRecord.set(record);
    } catch {
      if (requestVersion === this.recordRequestVersion && this.selectedAgentId() === agentId) {
        this.workRecordError.set('工作记录加载失败，请稍后重试。');
      }
    } finally {
      if (requestVersion === this.recordRequestVersion) {
        this.workRecordLoading.set(false);
      }
    }
  }

  private labelForStage(stage: WorkflowStage): string {
    return WORKFLOW_STEPS.find((step) => step.stage === stage)?.label ?? stage;
  }

  private labelForStatus(status: SessionStatus): string {
    const labels: Record<SessionStatus, string> = {
      draft: '待确认',
      ready: '准备中',
      analyzing: '运行中',
      'in-progress': '运行中',
      complete: '已完成',
      failed: '失败',
      cancelled: '已取消',
    };
    return labels[status];
  }
}
