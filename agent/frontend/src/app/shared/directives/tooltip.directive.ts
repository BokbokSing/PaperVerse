import { DOCUMENT } from '@angular/common';
import {
  Directive,
  ElementRef,
  HostListener,
  Input,
  OnChanges,
  OnDestroy,
  Renderer2,
  SimpleChanges,
  inject,
} from '@angular/core';

export type TooltipPlacement = 'top' | 'right' | 'bottom' | 'left';

@Directive({
  selector: '[pvTooltip]',
  standalone: true,
})
export class TooltipDirective implements OnChanges, OnDestroy {
  private static nextId = 0;

  @Input({ alias: 'pvTooltip', required: true }) content = '';
  @Input() pvTooltipPlacement: TooltipPlacement = 'top';
  @Input() pvTooltipDelay = 320;

  private readonly document = inject(DOCUMENT);
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly renderer = inject(Renderer2);
  private readonly tooltipId = `pv-tooltip-${TooltipDirective.nextId++}`;

  private tooltipElement: HTMLElement | null = null;
  private showTimer: number | null = null;
  private describedByBeforeOpen: string | null = null;

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['content'] && this.tooltipElement) {
      this.renderer.setProperty(this.tooltipElement, 'textContent', this.content.trim());
      this.positionTooltip();
    }
  }

  ngOnDestroy(): void {
    this.clearShowTimer();
    this.hide();
  }

  @HostListener('mouseenter')
  onMouseEnter(): void {
    this.scheduleShow();
  }

  @HostListener('mouseleave')
  onMouseLeave(): void {
    this.clearShowTimer();
    this.hide();
  }

  @HostListener('focusin')
  onFocusIn(): void {
    this.clearShowTimer();
    this.show();
  }

  @HostListener('focusout')
  onFocusOut(): void {
    this.hide();
  }

  @HostListener('window:resize')
  @HostListener('window:scroll')
  onViewportChange(): void {
    this.positionTooltip();
  }

  @HostListener('document:keydown.escape')
  onEscape(): void {
    this.clearShowTimer();
    this.hide();
  }

  private scheduleShow(): void {
    if (!this.content.trim() || this.tooltipElement || this.showTimer !== null) {
      return;
    }

    const view = this.document.defaultView;
    if (!view) {
      return;
    }

    this.showTimer = view.setTimeout(
      () => {
        this.showTimer = null;
        this.show();
      },
      Math.max(0, this.pvTooltipDelay),
    );
  }

  private show(): void {
    if (!this.content.trim() || this.tooltipElement) {
      return;
    }

    const tooltip = this.renderer.createElement('div') as HTMLElement;
    this.renderer.addClass(tooltip, 'pv-tooltip');
    this.renderer.setAttribute(tooltip, 'id', this.tooltipId);
    this.renderer.setAttribute(tooltip, 'role', 'tooltip');
    this.renderer.setAttribute(tooltip, 'data-placement', this.pvTooltipPlacement);
    this.renderer.setProperty(tooltip, 'textContent', this.content.trim());
    this.renderer.appendChild(this.document.body, tooltip);

    this.tooltipElement = tooltip;
    this.connectDescription();
    this.positionTooltip();
  }

  private hide(): void {
    if (!this.tooltipElement) {
      return;
    }

    this.renderer.removeChild(this.document.body, this.tooltipElement);
    this.tooltipElement = null;
    this.restoreDescription();
  }

  private connectDescription(): void {
    const host = this.elementRef.nativeElement;
    this.describedByBeforeOpen = host.getAttribute('aria-describedby');
    const ids = new Set((this.describedByBeforeOpen ?? '').split(/\s+/).filter(Boolean));
    ids.add(this.tooltipId);
    this.renderer.setAttribute(host, 'aria-describedby', [...ids].join(' '));
  }

  private restoreDescription(): void {
    const host = this.elementRef.nativeElement;
    if (this.describedByBeforeOpen) {
      this.renderer.setAttribute(host, 'aria-describedby', this.describedByBeforeOpen);
    } else {
      this.renderer.removeAttribute(host, 'aria-describedby');
    }
    this.describedByBeforeOpen = null;
  }

  private positionTooltip(): void {
    const tooltip = this.tooltipElement;
    const view = this.document.defaultView;
    if (!tooltip || !view) {
      return;
    }

    const hostRect = this.elementRef.nativeElement.getBoundingClientRect();
    const tooltipRect = tooltip.getBoundingClientRect();
    const gap = 8;
    const viewportPadding = 8;
    let left = hostRect.left + (hostRect.width - tooltipRect.width) / 2;
    let top = hostRect.top - tooltipRect.height - gap;

    if (this.pvTooltipPlacement === 'bottom') {
      top = hostRect.bottom + gap;
    } else if (this.pvTooltipPlacement === 'left') {
      left = hostRect.left - tooltipRect.width - gap;
      top = hostRect.top + (hostRect.height - tooltipRect.height) / 2;
    } else if (this.pvTooltipPlacement === 'right') {
      left = hostRect.right + gap;
      top = hostRect.top + (hostRect.height - tooltipRect.height) / 2;
    }

    left = Math.min(
      Math.max(left, viewportPadding),
      view.innerWidth - tooltipRect.width - viewportPadding,
    );
    top = Math.min(
      Math.max(top, viewportPadding),
      view.innerHeight - tooltipRect.height - viewportPadding,
    );

    this.renderer.setStyle(tooltip, 'left', `${Math.round(left)}px`);
    this.renderer.setStyle(tooltip, 'top', `${Math.round(top)}px`);
  }

  private clearShowTimer(): void {
    const view = this.document.defaultView;
    if (this.showTimer !== null && view) {
      view.clearTimeout(this.showTimer);
    }
    this.showTimer = null;
  }
}
