import { TestBed } from '@angular/core/testing';
import { lucideSettings } from '@ng-icons/lucide';
import { vi } from 'vitest';

import { IconButtonComponent } from './icon-button/icon-button';
import { ProgressBarComponent } from './progress-bar/progress-bar';
import {
  SegmentedControlComponent,
  SegmentedControlOption,
} from './segmented-control/segmented-control';
import { StatusBadgeComponent } from './status-badge/status-badge';
import { ToastComponent } from './toast/toast';
import { ToggleComponent } from './toggle/toggle';

describe('shared Paperverse controls', () => {
  it('keeps icon buttons accessible and suppresses disabled activation', async () => {
    await TestBed.configureTestingModule({ imports: [IconButtonComponent] }).compileComponents();
    const fixture = TestBed.createComponent(IconButtonComponent);
    fixture.componentRef.setInput('icon', lucideSettings);
    fixture.componentRef.setInput('label', '打开设置');
    fixture.componentRef.setInput('size', 'md');
    const activated = vi.fn();
    fixture.componentInstance.activated.subscribe(activated);
    fixture.detectChanges();

    const button = fixture.nativeElement.querySelector('button') as HTMLButtonElement;
    expect(button.getAttribute('aria-label')).toBe('打开设置');
    expect(button.classList).toContain('icon-button--md');

    button.click();
    expect(activated).toHaveBeenCalledOnce();

    fixture.componentRef.setInput('disabled', true);
    fixture.detectChanges();
    button.click();
    expect(activated).toHaveBeenCalledOnce();
  });

  it('supports pointer and arrow-key selection in segmented controls', async () => {
    await TestBed.configureTestingModule({
      imports: [SegmentedControlComponent],
    }).compileComponents();
    const fixture = TestBed.createComponent(SegmentedControlComponent);
    const options: readonly SegmentedControlOption[] = [
      { value: 'sync', label: '同步模式' },
      { value: 'info', label: '信息模式' },
    ];
    fixture.componentRef.setInput('options', options);
    fixture.componentRef.setInput('value', 'sync');
    fixture.componentRef.setInput('ariaLabel', '查看方式');
    const changes = vi.fn();
    fixture.componentInstance.valueChange.subscribe(changes);
    fixture.detectChanges();

    const buttons = fixture.nativeElement.querySelectorAll(
      '.segmented-control__option',
    ) as NodeListOf<HTMLButtonElement>;
    buttons.item(1).click();
    expect(changes).toHaveBeenLastCalledWith('info');

    buttons.item(0).focus();
    buttons
      .item(0)
      .dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    expect(changes).toHaveBeenLastCalledWith('info');
    expect(document.activeElement).toBe(buttons.item(1));
    expect(buttons.item(0).getAttribute('aria-checked')).toBe('true');
  });

  it('exposes a native switch contract without mutating the input', async () => {
    await TestBed.configureTestingModule({ imports: [ToggleComponent] }).compileComponents();
    const fixture = TestBed.createComponent(ToggleComponent);
    fixture.componentRef.setInput('label', '工坊通知');
    fixture.componentRef.setInput('checked', false);
    const changes = vi.fn();
    fixture.componentInstance.checkedChange.subscribe(changes);
    fixture.detectChanges();

    const button = fixture.nativeElement.querySelector('button') as HTMLButtonElement;
    expect(button.getAttribute('role')).toBe('switch');
    expect(button.getAttribute('aria-checked')).toBe('false');
    button.click();
    expect(changes).toHaveBeenCalledWith(true);
    expect(fixture.componentInstance.checked()).toBe(false);
  });

  it('clamps progress values and exposes the normalized value to assistive technology', async () => {
    await TestBed.configureTestingModule({ imports: [ProgressBarComponent] }).compileComponents();
    const fixture = TestBed.createComponent(ProgressBarComponent);
    fixture.componentRef.setInput('label', '展开图生成');
    fixture.componentRef.setInput('value', 128);
    fixture.detectChanges();

    const progressbar = fixture.nativeElement.querySelector('[role="progressbar"]') as HTMLElement;
    const fill = fixture.nativeElement.querySelector('.progress__fill') as HTMLElement;
    expect(progressbar.getAttribute('aria-valuenow')).toBe('100');
    expect(fill.style.width).toBe('100%');

    fixture.componentRef.setInput('value', -8);
    fixture.detectChanges();
    expect(progressbar.getAttribute('aria-valuenow')).toBe('0');

    fixture.componentRef.setInput('value', Number.NaN);
    fixture.detectChanges();
    expect(progressbar.getAttribute('aria-valuenow')).toBe('0');
  });

  it('renders status and toast semantics for asynchronous feedback', async () => {
    await TestBed.configureTestingModule({
      imports: [StatusBadgeComponent, ToastComponent],
    }).compileComponents();

    const badgeFixture = TestBed.createComponent(StatusBadgeComponent);
    badgeFixture.componentRef.setInput('label', '展开图制作中');
    badgeFixture.componentRef.setInput('tone', 'working');
    badgeFixture.detectChanges();
    expect(badgeFixture.nativeElement.querySelector('[role="status"]')?.textContent).toContain(
      '展开图制作中',
    );

    const toastFixture = TestBed.createComponent(ToastComponent);
    toastFixture.componentRef.setInput('message', '保存失败，请重试。');
    toastFixture.componentRef.setInput('tone', 'error');
    const dismissed = vi.fn();
    toastFixture.componentInstance.dismissed.subscribe(dismissed);
    toastFixture.detectChanges();
    expect(toastFixture.nativeElement.querySelector('section')?.getAttribute('role')).toBe('alert');
    (toastFixture.nativeElement.querySelector('.icon-button') as HTMLButtonElement).click();
    expect(dismissed).toHaveBeenCalledOnce();
  });
});
