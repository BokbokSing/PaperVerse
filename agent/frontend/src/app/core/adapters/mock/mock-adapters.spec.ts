import { TestBed } from '@angular/core/testing';
import { firstValueFrom, toArray } from 'rxjs';

import { CHAT_GATEWAY, SESSION_REPOSITORY } from '../../ports';
import { MockChatTiming, MOCK_CHAT_TIMING } from './mock-chat.gateway';
import { provideMockAdapters } from './mock-adapter.providers';

describe('mock adapters', () => {
  beforeEach(() => {
    const immediateTiming: MockChatTiming = { thinkingMs: 0, tokenMs: 0, completionMs: 0 };
    TestBed.configureTestingModule({
      providers: [provideMockAdapters(), { provide: MOCK_CHAT_TIMING, useValue: immediateTiming }],
    });
  });

  it('returns fresh fixture clones from the session repository', async () => {
    const repository = TestBed.inject(SESSION_REPOSITORY);
    const first = await repository.getDemoSessions();
    const second = await repository.getDemoSessions();

    expect(first).toEqual(second);
    expect(first).not.toBe(second);
    expect(first[0]).not.toBe(second[0]);
  });

  it('emits thinking and tokens, completes the reply, then exposes structured updates', async () => {
    const gateway = TestBed.inject(CHAT_GATEWAY);
    const events = await firstValueFrom(
      gateway
        .send({ sessionId: 'session-apple-active', messageId: 'message-test', text: '纸要厚一点' })
        .pipe(toArray()),
    );
    const tokens = events
      .filter((event) => event.type === 'token')
      .map((event) => event.token)
      .join('');

    expect(events[0].type).toBe('thinking');
    expect(events.at(-2)).toMatchObject({ type: 'completed', message: tokens });
    expect(events.at(-1)).toMatchObject({ type: 'structured-summary' });
  });
});
