import { Injectable, inject } from '@angular/core';
import { AgentTask, CreationSession, Proposal, WorkflowAdvanceResult } from '../../models';
import { WorkflowGateway } from '../../ports';
import { ProductBffClient } from './product-bff.client';
import { mapJob, mapSession } from './product-bff.mapper';

@Injectable()
export class ProductBffWorkflowGateway implements WorkflowGateway {
  private readonly client = inject(ProductBffClient);
  async getTasks(sessionId: string): Promise<readonly AgentTask[]> {
    return (await this.client.getJobs(sessionId)).map(mapJob);
  }
  async refreshSession(session: CreationSession): Promise<CreationSession> {
    const runId = session.backendRunId;
    const projectId = session.backendProjectId;
    if (!runId || !projectId) return session;
    const [run, project, jobs, events] = await Promise.all([
      this.client.getRun(runId),
      this.client.getProject(projectId),
      this.client.getJobs(runId).catch(() => []),
      this.client.getEvents(runId).catch(() => []),
    ]);
    return mapSession(run, project, jobs, events);
  }
  async refreshProposal(proposal: Proposal): Promise<Proposal> { return proposal; }
  async confirmProposal(session: CreationSession): Promise<WorkflowAdvanceResult> {
    await this.decide(session, 'approve');
    return { agentTasks: session.agentTasks, stage: session.stage, sessionStatus: 'complete', assistantMessage: '已批准真实运行。', hasStatusUpdate: true };
  }
  async decide(session: CreationSession, action: 'approve' | 'rerun' | 'stop'): Promise<CreationSession> {
    const runId = session.backendRunId;
    const projectId = session.backendProjectId;
    if (!runId || !projectId) throw new Error('该草稿还没有后端 Run');
    await this.client.decide(runId, action);
    return this.refreshSession(session);
  }
}
