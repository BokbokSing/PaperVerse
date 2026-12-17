import { Injectable, inject } from '@angular/core';

import { CreationSession } from '../../models';
import { SessionRepository } from '../../ports';
import { ClockService } from '../../utilities/clock.service';
import { cloneValue } from '../../utilities/clone';
import { RuntimeIdService } from '../../utilities/runtime-id.service';
import { DEMO_SESSIONS } from '../../../mocks/fixtures/workspace.fixtures';

@Injectable()
export class MockSessionRepository implements SessionRepository {
  private readonly clock = inject(ClockService);
  private readonly ids = inject(RuntimeIdService);

  async getDemoSessions(): Promise<readonly CreationSession[]> {
    return cloneValue(DEMO_SESSIONS);
  }

  async createBlankSession(): Promise<CreationSession> {
    const id = this.ids.next('session-untitled');
    const now = this.clock.nowIso();
    return {
      id,
      title: '未命名纸模',
      status: 'draft',
      stage: 'intent',
      referenceImage: null,
      messages: [
        {
          id: `message-${id}-welcome`,
          role: 'assistant',
          content: '这次想把什么想法折成纸模？告诉我主体、用途或手边的参考图就可以开始。',
          status: 'complete',
          createdAt: now,
        },
      ],
      notes: [],
      proposals: [],
      selectedProposalId: null,
      finalProposalId: null,
      agentTasks: [],
      suggestedPrompts: ['做一个桌面摆件', '从参考图开始', '适合新手的结构'],
      createdAt: now,
      updatedAt: now,
      origin: 'user',
    };
  }
}
