import { TestBed } from '@angular/core/testing';

import { DEFAULT_LOCAL_SETTINGS } from '../../../core/models';
import { SettingsModalComponent } from './settings-modal';

describe('SettingsModalComponent', () => {
  it('emits draft patches and keeps save disabled until the draft is dirty', () => {
    const fixture = TestBed.createComponent(SettingsModalComponent);
    fixture.componentRef.setInput('settings', DEFAULT_LOCAL_SETTINGS);
    const patches: unknown[] = [];
    fixture.componentInstance.patchRequested.subscribe((patch) => patches.push(patch));
    fixture.detectChanges();

    expect(
      (fixture.nativeElement.querySelector('.settings-modal__button--save') as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    (fixture.nativeElement.querySelector('[role="switch"]') as HTMLButtonElement).click();
    expect(patches).toEqual([{ emailNotifications: false }]);

    fixture.componentRef.setInput('dirty', true);
    fixture.detectChanges();
    expect(
      (fixture.nativeElement.querySelector('.settings-modal__button--save') as HTMLButtonElement)
        .disabled,
    ).toBe(false);
  });
});
