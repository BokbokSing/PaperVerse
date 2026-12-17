import { Provider } from '@angular/core';

import {
  AGENT_WORK_RECORD_GATEWAY,
  ARTIFACT_REPOSITORY,
  CHAT_GATEWAY,
  SESSION_REPOSITORY,
  SETTINGS_REPOSITORY,
  USER_REPOSITORY,
  WORKFLOW_GATEWAY,
} from '../../ports';
import { MockAgentWorkRecordGateway } from './mock-agent-work-record.gateway';
import { MockArtifactRepository } from './mock-artifact.repository';
import { MockChatGateway } from './mock-chat.gateway';
import { MockSessionRepository } from './mock-session.repository';
import { MockSettingsRepository } from './mock-settings.repository';
import { MockUserRepository } from './mock-user.repository';
import { MockWorkflowGateway } from './mock-workflow.gateway';

export function provideMockAdapters(): Provider[] {
  return [
    { provide: AGENT_WORK_RECORD_GATEWAY, useClass: MockAgentWorkRecordGateway },
    { provide: SESSION_REPOSITORY, useClass: MockSessionRepository },
    { provide: CHAT_GATEWAY, useClass: MockChatGateway },
    { provide: WORKFLOW_GATEWAY, useClass: MockWorkflowGateway },
    { provide: ARTIFACT_REPOSITORY, useClass: MockArtifactRepository },
    { provide: USER_REPOSITORY, useClass: MockUserRepository },
    { provide: SETTINGS_REPOSITORY, useClass: MockSettingsRepository },
  ];
}
