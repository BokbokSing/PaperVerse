import { Injectable } from '@angular/core';

import { UserProfile } from '../../models';
import { UserRepository } from '../../ports';
import { cloneValue } from '../../utilities/clone';
import { CURRENT_USER } from '../../../mocks/fixtures/user.fixtures';

@Injectable()
export class MockUserRepository implements UserRepository {
  async getCurrentUser(): Promise<UserProfile> {
    return cloneValue(CURRENT_USER);
  }
}
