import { InjectionToken } from '@angular/core';

import { AgentWorkRecord } from '../models';

export interface AgentWorkRecordGateway {
  getRecord(sessionId: string, agentId: string): Promise<AgentWorkRecord | null>;
}

export const AGENT_WORK_RECORD_GATEWAY = new InjectionToken<AgentWorkRecordGateway>(
  'AgentWorkRecordGateway',
);
