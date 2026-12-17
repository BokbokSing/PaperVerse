import { Injectable, inject } from '@angular/core';
import { AgentWorkRecord } from '../../models';
import { AgentWorkRecordGateway } from '../../ports';
import { ProductBffClient } from './product-bff.client';
import { mapJob, mapStage } from './product-bff.mapper';

@Injectable()
export class ProductBffAgentWorkRecordGateway implements AgentWorkRecordGateway {
  private readonly client = inject(ProductBffClient);
  async getRecord(sessionId: string, agentId: string): Promise<AgentWorkRecord | null> {
    const job = (await this.client.getJobs(sessionId)).find((item) => item.job_id === agentId);
    if (!job) return null;
    const task = mapJob(job, 0);
    // The Tool Gateway contract calls its terminal timestamp `finished_at`,
    // while older Product BFF records used `completed_at`. Accept both so a
    // completed job never appears unfinished in the work-record dialog.
    const completedAt = job.completed_at ?? job.finished_at;
    const startedAtMs = job.started_at ? Date.parse(job.started_at) : Number.NaN;
    const completedAtMs = completedAt ? Date.parse(completedAt) : Number.NaN;
    const status =
      task.status === 'complete'
        ? 'complete'
        : task.status === 'blocked'
          ? 'failed'
          : task.status === 'working'
            ? 'running'
            : 'queued';
    return {
      sessionId,
      agentId,
      fetchedAt: new Date().toISOString(),
      entries: [
        {
          id: `${job.job_id}-record`,
          stage: mapStage(job.tool_name ?? job.tool),
          status,
          startedAt: job.started_at,
          completedAt,
          durationMs:
            Number.isFinite(startedAtMs) && Number.isFinite(completedAtMs)
              ? Math.max(0, completedAtMs - startedAtMs)
              : undefined,
          input: task.summary,
          output: task.currentTask,
          artifacts: (job.artifacts ?? []).map((item) => ({
            id: item.artifact_id,
            label: item.label ?? item.name ?? item.artifact_id,
            kind: item.media_type?.includes('model') ? 'model' : 'report',
            url: `/api/v2/gateway-artifacts/${encodeURIComponent(item.artifact_id)}/view`,
          })),
          error: task.status === 'blocked' ? task.currentTask : undefined,
          nextStep:
            task.status === 'complete'
              ? '生成文件已交给下一制作步骤。'
              : task.status === 'blocked'
                ? '请查看错误证据，然后重新运行。'
                : '等待制作任务状态更新。',
        },
      ],
    };
  }
}
