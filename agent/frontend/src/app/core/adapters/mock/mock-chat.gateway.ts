import { InjectionToken, Injectable, inject } from '@angular/core';
import { Observable, concat, from, of } from 'rxjs';
import { concatMap, delay } from 'rxjs/operators';

import { ChatGateway } from '../../ports';
import { ChatRequest, ChatStreamEvent } from '../../models';
import { resolveMockChat } from '../../../mocks/rules/chat-rules';

export interface MockChatTiming {
  readonly thinkingMs: number;
  readonly tokenMs: number;
  readonly completionMs: number;
}

export const MOCK_CHAT_TIMING = new InjectionToken<MockChatTiming>('MockChatTiming', {
  providedIn: 'root',
  factory: () => ({ thinkingMs: 420, tokenMs: 75, completionMs: 100 }),
});

@Injectable()
export class MockChatGateway implements ChatGateway {
  private readonly timing = inject(MOCK_CHAT_TIMING);

  send(request: ChatRequest): Observable<ChatStreamEvent> {
    const resolution = resolveMockChat(request.text);
    const tokenEvents = chunkText(resolution.reply, 5).map((token): ChatStreamEvent => ({
      type: 'token',
      token,
    }));
    const summaryEvent: ChatStreamEvent = {
      type: 'structured-summary',
      updates: resolution.updates.map((update) => ({
        noteKind: update.kind,
        content: update.content,
        reason: update.reason,
      })),
    };

    return concat(
      of<ChatStreamEvent>({ type: 'thinking', label: '正在整理需求' }).pipe(
        delay(this.timing.thinkingMs),
      ),
      from(tokenEvents).pipe(concatMap((event) => of(event).pipe(delay(this.timing.tokenMs)))),
      of<ChatStreamEvent>({ type: 'completed', message: resolution.reply }).pipe(
        delay(this.timing.completionMs),
      ),
      of(summaryEvent),
    );
  }
}

function chunkText(text: string, size: number): readonly string[] {
  const characters = Array.from(text);
  const chunks: string[] = [];
  for (let index = 0; index < characters.length; index += size) {
    chunks.push(characters.slice(index, index + size).join(''));
  }
  return chunks;
}
