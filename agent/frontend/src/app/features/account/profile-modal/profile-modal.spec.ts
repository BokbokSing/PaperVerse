import { TestBed } from '@angular/core/testing';

import { UserProfile } from '../../../core/models';
import { ProfileModalComponent } from './profile-modal';

const USER: UserProfile = {
  id: 'user-test',
  username: 'fiberball',
  email: 'fiberball@paperverse.com',
  avatar: '/avatar.png',
  artifactCount: 4,
};

describe('ProfileModalComponent', () => {
  it('renders read-only profile fields and emits the visual edit action', () => {
    const fixture = TestBed.createComponent(ProfileModalComponent);
    fixture.componentRef.setInput('user', USER);
    const edited = vi.fn();
    fixture.componentInstance.editRequested.subscribe(edited);
    fixture.detectChanges();

    const fields = Array.from(
      fixture.nativeElement.querySelectorAll('input'),
    ) as HTMLInputElement[];
    expect(fields.map((field) => field.value)).toEqual(['fiberball', 'fiberball@paperverse.com']);
    expect(fields.every((field) => field.readOnly)).toBe(true);
    (
      fixture.nativeElement.querySelector('.profile-modal__identity button') as HTMLButtonElement
    ).click();
    expect(edited).toHaveBeenCalledOnce();
  });
});
