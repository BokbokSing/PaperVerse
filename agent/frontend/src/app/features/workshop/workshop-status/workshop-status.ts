import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideBatteryFull, lucideMaximize2, lucideWifi } from '@ng-icons/lucide';

import { CreationSession, WorkflowStage } from '../../../core/models';
import { runStatusLabel } from '../../../core/adapters/product-bff/product-bff.mapper';
import { IconButtonComponent } from '../../../shared/components';
import { AgentTaskRowComponent } from '../agent-task-row/agent-task-row';
import {
  Workshop3dSceneComponent,
  WorkshopAgentActivation,
} from '../workshop-3d-scene/workshop-3d-scene';

export interface WorkshopAgentOpenRequest {
  readonly agentId: string;
  readonly trigger: HTMLElement;
}

@Component({
  selector: 'pv-workshop-status',
  imports: [AgentTaskRowComponent, IconButtonComponent, NgIcon, Workshop3dSceneComponent],
  templateUrl: './workshop-status.html',
  styleUrl: './workshop-status.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class WorkshopStatusComponent {
  readonly session = input.required<CreationSession>();
  readonly paused = input(false);
  readonly fullscreenRequested = output<HTMLElement>();
  readonly agentOpenRequested = output<WorkshopAgentOpenRequest>();
  readonly runDecisionRequested = output<'approve' | 'rerun' | 'stop'>();
  readonly allArtifactsRequested = output<HTMLElement>();

  protected readonly maximizeIcon = lucideMaximize2;
  protected readonly wifiIcon = lucideWifi;
  protected readonly batteryIcon = lucideBatteryFull;
  protected readonly stageLabel = computed(() => {
    const status = this.session().backendStatus;
    if (status === 'awaiting_human_review') return '制作遇到问题，需要处理';
    if (status === 'awaiting_approval') return '制作完成，等待批准';
    if (status === 'failed') return '制作失败';
    if (status === 'cancelled') return '已停止';
    if (status === 'completed') return '制作完成';
    if (status === 'preparing') return '正在准备制作';
    return this.labelForStage(this.session().stage);
  });
  protected readonly backendStatusLabel = computed(() =>
    runStatusLabel(this.session().backendStatus ?? this.session().status),
  );
  protected readonly currentTimeLabel = computed(() =>
    this.formatTime(this.session().coordination?.updatedAt ?? this.session().updatedAt, false),
  );
  protected readonly currentStepCount = computed(
    () => new Set(this.session().agentTasks.map((task) => task.name)).size,
  );
  protected readonly historicalAttemptCount = computed(
    () => this.session().agentTasks.length - this.currentStepCount(),
  );
  protected readonly sceneAgentTasks = computed(() => {
    const latestByName = new Map<string, CreationSession['agentTasks'][number]>();
    for (const task of this.session().agentTasks) latestByName.set(task.name, task);
    return [...latestByName.values()];
  });
  protected readonly highlightedAgentId = signal<string | null>(null);

  protected requestFullscreen(event: MouseEvent): void {
    this.fullscreenRequested.emit(event.currentTarget as HTMLElement);
  }

  protected requestAllArtifacts(event: MouseEvent): void {
    this.allArtifactsRequested.emit(event.currentTarget as HTMLElement);
  }

  protected openAgent(request: WorkshopAgentActivation): void {
    this.agentOpenRequested.emit(request);
  }

  protected openAgentFromRow(agentId: string, trigger: HTMLElement): void {
    this.agentOpenRequested.emit({ agentId, trigger });
  }

  protected highlightAgent(agentId: string, highlighted: boolean): void {
    this.highlightedAgentId.update((currentAgentId) => {
      return highlighted ? agentId : currentAgentId === agentId ? null : currentAgentId;
    });
  }

  protected eventTimeLabel(timestamp: string): string {
    return this.formatTime(timestamp, true);
  }

  protected coordinationStateLabel(): string {
    if (this.session().backendStatus === 'completed') return '已完成';
    if (this.session().backendStatus === 'awaiting_approval') return '待批准';
    const labels = {
      waiting: '已停止',
      working: '进行中',
      complete: '已交付执行',
      attention: '需要关注',
      failed: '失败',
    } as const;
    return labels[this.session().coordination?.state ?? 'waiting'];
  }

  private formatTime(timestamp: string, withSeconds: boolean): string {
    const value = new Date(timestamp);
    if (Number.isNaN(value.getTime())) return '--:--';
    return new Intl.DateTimeFormat('zh-CN', {
      hour: '2-digit',
      minute: '2-digit',
      ...(withSeconds ? { second: '2-digit' } : {}),
      hour12: false,
    }).format(value);
  }

  private labelForStage(stage: WorkflowStage): string {
    const labels: Record<WorkflowStage, string> = {
      intent: '需求理解中',
      vision: '视觉分析中',
      structure: '结构分析中',
      unfold: '展开图生成中',
      texture: '纹理渲染中',
      quality: '可制作性检查中',
      assembly: '组装说明生成中',
    };
    return labels[stage];
  }
}
