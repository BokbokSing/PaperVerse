import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideFileText, lucideHammer } from '@ng-icons/lucide';

import { AgentStatus, AgentTask, WorkflowStage } from '../../../core/models';
import { ProgressBarComponent } from '../../../shared/components';

@Component({
  selector: 'pv-agent-task-row',
  imports: [NgIcon, ProgressBarComponent],
  templateUrl: './agent-task-row.html',
  styleUrl: './agent-task-row.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AgentTaskRowComponent {
  readonly task = input.required<AgentTask>();
  readonly highlighted = input(false);
  readonly activated = output<HTMLElement>();
  readonly highlightedChange = output<boolean>();

  protected readonly documentIcon = lucideFileText;
  protected readonly makingIcon = lucideHammer;

  protected statusLabel(status: AgentStatus): string {
    const labels: Record<AgentStatus, string> = {
      waiting: '等待中',
      working: '工作中',
      complete: '已完成',
      blocked: '需处理',
    };
    return labels[status];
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

  protected activate(event: Event): void {
    this.activated.emit(event.currentTarget as HTMLElement);
  }

  protected handleKeydown(event: KeyboardEvent): void {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    this.activate(event);
  }
}
