import { NgTemplateOutlet } from '@angular/common';
import { A11yModule } from '@angular/cdk/a11y';
import { ChangeDetectionStrategy, Component, HostListener, inject } from '@angular/core';

import { OverlayService } from './overlay.service';

@Component({
  selector: 'pv-overlay-host',
  imports: [A11yModule, NgTemplateOutlet],
  templateUrl: './overlay-host.html',
  styleUrl: './overlay-host.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class OverlayHostComponent {
  protected readonly overlay = inject(OverlayService);
  protected readonly templateContext = {
    close: () => this.overlay.requestClose('action'),
  };

  @HostListener('document:keydown.escape', ['$event'])
  protected handleEscape(event: Event): void {
    if (this.overlay.requestClose('escape')) {
      event.preventDefault();
      event.stopPropagation();
    }
  }

  protected handleBackdropClick(event: MouseEvent): void {
    if (event.target === event.currentTarget) {
      this.overlay.requestClose('backdrop');
    }
  }
}
