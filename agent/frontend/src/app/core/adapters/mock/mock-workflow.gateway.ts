import { Injectable } from '@angular/core';

import { AgentTask, CreationSession, Proposal, WorkflowAdvanceResult } from '../../models';
import { WorkflowGateway } from '../../ports';
import { cloneValue } from '../../utilities/clone';
import { DEMO_SESSIONS } from '../../../mocks/fixtures/workspace.fixtures';
import { advanceProposalRevision } from '../../../mocks/rules/proposal-rules';
import { advanceWorkflowAfterConfirmation } from '../../../mocks/rules/workflow-rules';

@Injectable()
export class MockWorkflowGateway implements WorkflowGateway {
  async refreshSession(session: CreationSession): Promise<CreationSession> {
    return cloneValue(session);
  }
  async decide(session: CreationSession): Promise<CreationSession> {
    return cloneValue(session);
  }
  async getTasks(sessionId: string): Promise<readonly AgentTask[]> {
    return cloneValue(DEMO_SESSIONS.find((session) => session.id === sessionId)?.agentTasks ?? []);
  }

  async refreshProposal(proposal: Proposal): Promise<Proposal> {
    return cloneValue(advanceProposalRevision(proposal));
  }

  async confirmProposal(
    session: CreationSession,
    proposalId: string,
  ): Promise<WorkflowAdvanceResult> {
    return cloneValue(advanceWorkflowAfterConfirmation(session, proposalId));
  }
}
