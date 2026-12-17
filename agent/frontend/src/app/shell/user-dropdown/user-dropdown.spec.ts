import { TestBed } from '@angular/core/testing';

import { UserDropdownComponent } from './user-dropdown';

describe('UserDropdownComponent', () => {
  it('focuses the first menu item and emits semantic actions', async () => {
    const fixture = TestBed.createComponent(UserDropdownComponent);
    const actions: string[] = [];
    fixture.componentInstance.actionSelected.subscribe((action) => actions.push(action));
    fixture.detectChanges();
    await fixture.whenStable();

    const items = fixture.nativeElement.querySelectorAll('[role="menuitem"]');
    expect(items[0]).toBe(document.activeElement);
    (items[1] as HTMLButtonElement).click();
    (items[2] as HTMLButtonElement).click();
    expect(actions).toEqual(['settings', 'logout']);
  });
});
