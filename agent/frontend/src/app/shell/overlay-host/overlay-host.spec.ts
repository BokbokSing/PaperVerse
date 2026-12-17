import { Component, TemplateRef, inject } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { OverlayHostComponent } from './overlay-host';
import { OverlayService } from './overlay.service';

@Component({
  imports: [OverlayHostComponent],
  template: `
    <button #trigger type="button" (click)="open(dialog, trigger)">打开预览</button>
    <ng-template #dialog>
      <button data-dialog-action type="button">弹窗操作</button>
    </ng-template>
    <pv-overlay-host />
  `,
})
class OverlayTestHostComponent {
  readonly overlays = inject(OverlayService);

  open(template: TemplateRef<unknown>, trigger: HTMLButtonElement): void {
    this.overlays.open({
      id: 'test-overlay',
      ariaLabel: '测试弹窗',
      template,
      trigger,
      size: 'compact',
    });
  }
}

describe('OverlayHostComponent', () => {
  const wait = (duration: number) => new Promise((resolve) => setTimeout(resolve, duration));

  afterEach(() => {
    TestBed.inject(OverlayService).forceClose();
    document.body.classList.remove('pv-overlay-open');
  });

  it('closes with Escape, unlocks scrolling, and restores trigger focus', async () => {
    TestBed.configureTestingModule({ imports: [OverlayTestHostComponent] });
    const fixture = TestBed.createComponent(OverlayTestHostComponent);
    fixture.detectChanges();
    const trigger = fixture.nativeElement.querySelector('button') as HTMLButtonElement;

    trigger.focus();
    trigger.click();
    fixture.detectChanges();
    await wait(24);
    fixture.detectChanges();

    expect(document.body.classList).toContain('pv-overlay-open');
    expect(fixture.nativeElement.querySelector('[role="dialog"]')?.getAttribute('aria-label')).toBe(
      '测试弹窗',
    );
    expect(fixture.nativeElement.querySelectorAll('.cdk-focus-trap-anchor')).toHaveLength(2);
    const dialogAction = fixture.nativeElement.querySelector(
      '[data-dialog-action]',
    ) as HTMLButtonElement;
    dialogAction.focus();
    expect(document.activeElement).toBe(dialogAction);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    await wait(200);
    fixture.detectChanges();
    await wait(0);

    expect(fixture.nativeElement.querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.classList).not.toContain('pv-overlay-open');
    expect(document.activeElement).toBe(trigger);
  });

  it('honors a close guard before entering the leave phase', async () => {
    TestBed.configureTestingModule({ imports: [OverlayTestHostComponent] });
    const fixture = TestBed.createComponent(OverlayTestHostComponent);
    fixture.detectChanges();
    const service = TestBed.inject(OverlayService);
    const trigger = fixture.nativeElement.querySelector('button') as HTMLButtonElement;

    trigger.click();
    fixture.detectChanges();
    await wait(24);
    const activeTemplate = service.state()?.config.template;
    service.forceClose();

    expect(activeTemplate).toBeTruthy();
    service.open({
      id: 'guarded-overlay',
      ariaLabel: '有未保存更改',
      template: activeTemplate!,
      trigger,
      canClose: () => false,
    });
    fixture.detectChanges();
    await wait(24);

    expect(service.requestClose('backdrop')).toBe(false);
    expect(service.state()?.phase).toBe('open');
    service.forceClose();
  });
});
