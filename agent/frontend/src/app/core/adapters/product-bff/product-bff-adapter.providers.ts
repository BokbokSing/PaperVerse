import { Provider } from '@angular/core';
import { AGENT_WORK_RECORD_GATEWAY, ARTIFACT_REPOSITORY, CHAT_GATEWAY, SESSION_REPOSITORY, SETTINGS_REPOSITORY, USER_REPOSITORY, WORKFLOW_GATEWAY } from '../../ports';
import { MockSettingsRepository } from '../mock/mock-settings.repository';
import { MockUserRepository } from '../mock/mock-user.repository';
import { ProductBffAgentWorkRecordGateway } from './product-bff-agent-work-record.gateway';
import { ProductBffArtifactRepository } from './product-bff-artifact.repository';
import { ProductBffChatGateway } from './product-bff-chat.gateway';
import { ProductBffSessionRepository } from './product-bff-session.repository';
import { ProductBffWorkflowGateway } from './product-bff-workflow.gateway';

export function provideProductBffAdapters(): Provider[] {
  return [
    { provide: AGENT_WORK_RECORD_GATEWAY, useClass: ProductBffAgentWorkRecordGateway },
    { provide: SESSION_REPOSITORY, useClass: ProductBffSessionRepository },
    { provide: CHAT_GATEWAY, useClass: ProductBffChatGateway },
    { provide: WORKFLOW_GATEWAY, useClass: ProductBffWorkflowGateway },
    { provide: ARTIFACT_REPOSITORY, useClass: ProductBffArtifactRepository },
    { provide: USER_REPOSITORY, useClass: MockUserRepository },
    { provide: SETTINGS_REPOSITORY, useClass: MockSettingsRepository },
  ];
}
