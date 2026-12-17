import { InjectionToken } from '@angular/core';

import { CreationSession } from '../models';

export interface SessionRepository {
  getDemoSessions(): Promise<readonly CreationSession[]>;
  createBlankSession(): Promise<CreationSession>;
}

export const SESSION_REPOSITORY = new InjectionToken<SessionRepository>('SessionRepository');
