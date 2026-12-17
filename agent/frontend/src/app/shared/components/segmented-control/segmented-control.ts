import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';

export interface SegmentedControlOption {
  readonly value: string;
  readonly label: string;
  readonly disabled?: boolean;
}

@Component({
  selector: 'pv-segmented-control',
  templateUrl: './segmented-control.html',
  styleUrl: './segmented-control.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SegmentedControlComponent {
  readonly options = input.required<readonly SegmentedControlOption[]>();
  readonly value = input.required<string>();
  readonly ariaLabel = input.required<string>();
  readonly disabled = input(false);
  readonly size = input<'sm' | 'md'>('md');
  readonly variant = input<'default' | 'brand'>('default');
  readonly valueChange = output<string>();

  protected readonly focusableIndex = computed(() => {
    const selectedIndex = this.options().findIndex(
      (option) => option.value === this.value() && !option.disabled,
    );
    return selectedIndex >= 0
      ? selectedIndex
      : this.options().findIndex((option) => !option.disabled);
  });

  protected select(option: SegmentedControlOption): void {
    if (!this.disabled() && !option.disabled && option.value !== this.value()) {
      this.valueChange.emit(option.value);
    }
  }

  protected handleKeydown(event: KeyboardEvent, currentIndex: number): void {
    if (this.disabled()) {
      return;
    }

    const enabledIndices = this.options()
      .map((option, index) => ({ option, index }))
      .filter(({ option }) => !option.disabled)
      .map(({ index }) => index);
    const enabledPosition = enabledIndices.indexOf(currentIndex);

    if (enabledPosition < 0 || enabledIndices.length === 0) {
      return;
    }

    let targetPosition: number;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      targetPosition = (enabledPosition + 1) % enabledIndices.length;
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      targetPosition = (enabledPosition - 1 + enabledIndices.length) % enabledIndices.length;
    } else if (event.key === 'Home') {
      targetPosition = 0;
    } else if (event.key === 'End') {
      targetPosition = enabledIndices.length - 1;
    } else {
      return;
    }

    event.preventDefault();
    const targetIndex = enabledIndices[targetPosition];
    this.select(this.options()[targetIndex]);

    const group = (event.currentTarget as HTMLElement).parentElement;
    const buttons = group?.querySelectorAll<HTMLButtonElement>('.segmented-control__option');
    buttons?.item(targetIndex).focus();
  }
}
