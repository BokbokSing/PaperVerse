import { InjectionToken } from '@angular/core';
import { Observable } from 'rxjs';

import { ChatRequest, ChatStreamEvent } from '../models';

export interface ChatGateway {
  send(request: ChatRequest): Observable<ChatStreamEvent>;
}

export const CHAT_GATEWAY = new InjectionToken<ChatGateway>('ChatGateway');
