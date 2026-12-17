import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  inject,
  input,
  output,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideFileText, lucideHammer, lucideRefreshCw, lucideX } from '@ng-icons/lucide';

import {
  AgentTask,
  AgentWorkRecord,
  AgentWorkRecordStatus,
  WorkflowStage,
} from '../../../core/models';
import { IconButtonComponent, ProgressBarComponent } from '../../../shared/components';

@Component({
  selector: 'pv-agent-work-record',
  imports: [IconButtonComponent, NgIcon, ProgressBarComponent],
  templateUrl: './agent-work-record.html',
  styleUrl: './agent-work-record.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AgentWorkRecordComponent implements AfterViewInit {
  readonly task = input.required<AgentTask>();
  readonly record = input<AgentWorkRecord | null>(null);
  readonly loading = input(false);
  readonly error = input<string | null>(null);
  readonly closeRequested = output<void>();
  readonly retryRequested = output<void>();

  protected readonly closeIcon = lucideX;
  protected readonly documentIcon = lucideFileText;
  protected readonly makingIcon = lucideHammer;
  protected readonly retryIcon = lucideRefreshCw;
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  ngAfterViewInit(): void {
    const closeButton = this.host.nativeElement.querySelector<HTMLButtonElement>(
      '[aria-label="关闭 Agent 工作记录"]',
    );
    queueMicrotask(() => closeButton?.focus());
  }

  protected stageLabel(stage: WorkflowStage): string {
    const labels: Record<WorkflowStage, string> = {
      intent: '意图分析',
      vision: '视觉分析',
      structure: '结构生成',
      unfold: '展开计算',
      texture: '纹理渲染',
      quality: '质量评审',
      assembly: '组装指引',
    };
    return labels[stage];
  }

  protected recordStatusLabel(status: AgentWorkRecordStatus): string {
    const labels: Record<AgentWorkRecordStatus, string> = {
      queued: '等待',
      running: '进行中',
      complete: '完成',
      failed: '异常',
    };
    return labels[status];
  }

  protected durationLabel(durationMs: number | undefined): string {
    if (durationMs === undefined) {
      return '尚未完成';
    }
    const minutes = Math.floor(durationMs / 60_000);
    const seconds = Math.round((durationMs % 60_000) / 1000);
    return minutes > 0 ? `${minutes} 分 ${seconds} 秒` : `${seconds} 秒`;
  }
}
