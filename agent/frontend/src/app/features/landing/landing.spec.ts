import { TestBed } from '@angular/core/testing';

import { LandingComponent } from './landing';

describe('LandingComponent', () => {
  it('renders the brand and emits the start command', () => {
    const fixture = TestBed.createComponent(LandingComponent);
    const started = vi.fn();
    fixture.componentInstance.started.subscribe(started);
    fixture.detectChanges();

    const element: HTMLElement = fixture.nativeElement;
    expect(element.querySelector('h1')?.textContent).toContain('Paperverse');
    expect(element.querySelectorAll('.landing__badges button')).toHaveLength(3);
    expect(element.querySelectorAll('[data-landing-prop]')).toHaveLength(4);
    expect(
      element.querySelector('[data-landing-static="ruler"]')?.classList.contains('cdk-drag'),
    ).toBe(false);
    expect(element.querySelectorAll('[data-landing-paper]')).toHaveLength(2);

    const start = [...element.querySelectorAll('button')].find(
      (button) => button.textContent?.trim() === '开始',
    )!;
    start.click();
    expect(started).toHaveBeenCalledOnce();
  });

  it('creates a short local confetti burst from clickable brand elements', () => {
    const fixture = TestBed.createComponent(LandingComponent);
    fixture.detectChanges();

    (fixture.nativeElement.querySelector('.landing__badges button') as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelectorAll('.landing__confetti')).toHaveLength(28);
  });
});
