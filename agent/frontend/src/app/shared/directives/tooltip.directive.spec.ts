import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { TooltipDirective } from './tooltip.directive';

@Component({
  imports: [TooltipDirective],
  template: '<button aria-describedby="existing-help" pvTooltip="打开设置">设置</button>',
})
class TooltipTestHostComponent {}

describe('TooltipDirective', () => {
  it('creates an accessible tooltip on focus and restores prior descriptions', async () => {
    await TestBed.configureTestingModule({
      imports: [TooltipTestHostComponent],
    }).compileComponents();
    const fixture = TestBed.createComponent(TooltipTestHostComponent);
    fixture.detectChanges();
    const button = fixture.nativeElement.querySelector('button') as HTMLButtonElement;

    button.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    fixture.detectChanges();

    const tooltip = document.body.querySelector('[role="tooltip"]') as HTMLElement;
    expect(tooltip?.textContent).toBe('打开设置');
    expect(button.getAttribute('aria-describedby')).toContain('existing-help');
    expect(button.getAttribute('aria-describedby')).toContain(tooltip.id);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(document.body.querySelector('[role="tooltip"]')).toBeNull();
    expect(button.getAttribute('aria-describedby')).toBe('existing-help');

    fixture.destroy();
  });
});
