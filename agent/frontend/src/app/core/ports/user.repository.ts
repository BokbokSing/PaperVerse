import { InjectionToken } from '@angular/core';

import { UserProfile } from '../models';

export interface UserRepository {
  getCurrentUser(): Promise<UserProfile>;
}

export const USER_REPOSITORY = new InjectionToken<UserRepository>('UserRepository');
