import { InjectionToken } from '@angular/core';

import { AgentTask, CreationSession, Proposal, WorkflowAdvanceResult } from '../models';

export interface WorkflowGateway {
  getTasks(sessionId: string): Promise<readonly AgentTask[]>;
  refreshSession(session: CreationSession): Promise<CreationSession>;
  refreshProposal(proposal: Proposal): Promise<Proposal>;
  confirmProposal(session: CreationSession, proposalId: string): Promise<WorkflowAdvanceResult>;
  decide(session: CreationSession, action: 'approve' | 'rerun' | 'stop'): Promise<CreationSession>;
}

export const WORKFLOW_GATEWAY = new InjectionToken<WorkflowGateway>('WorkflowGateway');
