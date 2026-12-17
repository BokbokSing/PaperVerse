import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';
import { NgIcon } from '@ng-icons/core';

import { TooltipDirective, TooltipPlacement } from '../../directives/tooltip.directive';

export type IconButtonSize = 'sm' | 'md' | 'lg';
export type IconButtonVariant = 'ghost' | 'surface' | 'dark' | 'accent';

@Component({
  selector: 'pv-icon-button',
  imports: [NgIcon, TooltipDirective],
  templateUrl: './icon-button.html',
  styleUrl: './icon-button.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class IconButtonComponent {
  readonly icon = input.required<string>();
  readonly label = input.required<string>();
  readonly tooltip = input<string | null>(null);
  readonly tooltipPlacement = input<TooltipPlacement>('top');
  readonly size = input<IconButtonSize>('md');
  readonly variant = input<IconButtonVariant>('ghost');
  readonly disabled = input(false);
  readonly pressed = input<boolean | null>(null);
  readonly badge = input<string | number | null>(null);
  readonly buttonType = input<'button' | 'submit' | 'reset'>('button');
  readonly activated = output<MouseEvent>();

  protected readonly tooltipText = computed(() => this.tooltip() ?? this.label());
  protected readonly iconSize = computed(() => {
    const sizes: Record<IconButtonSize, string> = { sm: '16', md: '19', lg: '22' };
    return sizes[this.size()];
  });

  protected activate(event: MouseEvent): void {
    if (!this.disabled()) {
      this.activated.emit(event);
    }
  }
}
