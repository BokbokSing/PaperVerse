import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideDownload, lucideLink2, lucidePrinter, lucideRotateCcw } from '@ng-icons/lucide';

import { ArtifactPart } from '../../../core/models';
import { IconButtonComponent } from '../../../shared/components';
import { TooltipDirective } from '../../../shared/directives/tooltip.directive';
import { ArtifactPreviewTarget, ArtifactViewerData } from '../artifact-viewer-data';
import { GlbPreviewComponent } from '../glb-preview/glb-preview';

interface PointerOrigin {
  readonly x: number;
  readonly y: number;
}

@Component({
  selector: 'pv-linked-preview',
  imports: [GlbPreviewComponent, IconButtonComponent, NgIcon, TooltipDirective],
  templateUrl: './linked-preview.html',
  styleUrl: './linked-preview.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LinkedPreviewComponent {
  readonly data = input.required<ArtifactViewerData>();
  readonly selectedPartId = input.required<string>();
  readonly fileActionsEnabled = input(false);
  readonly selectedPartIdChange = output<string>();
  readonly printRequested = output<ArtifactPreviewTarget>();

  protected readonly linkIcon = lucideLink2;
  protected readonly resetIcon = lucideRotateCcw;
  protected readonly printIcon = lucidePrinter;
  protected readonly downloadIcon = lucideDownload;
  protected readonly tilt = signal({ x: 0, y: 0 });
  protected readonly selectedPart = computed(
    () =>
      this.data().partMap.parts.find((part) => part.id === this.selectedPartId()) ??
      this.data().partMap.parts[0],
  );
  protected readonly modelTransform = computed(() => {
    const tilt = this.tilt();
    return `perspective(900px) translate3d(${tilt.x * 0.18}px, ${tilt.y * 0.12}px, 0) rotateX(${-tilt.y * 0.12}deg) rotateY(${tilt.x * 0.12}deg)`;
  });
  private readonly pointerOrigin = signal<PointerOrigin | null>(null);

  protected selectPart(part: ArtifactPart): void {
    this.selectedPartIdChange.emit(part.id);
  }

  protected cyclePart(): void {
    const parts = this.data().partMap.parts;
    const index = parts.findIndex((part) => part.id === this.selectedPartId());
    const next = parts[(index + 1 + parts.length) % parts.length];
    if (next) {
      this.selectedPartIdChange.emit(next.id);
    }
  }

  protected beginDrag(event: PointerEvent): void {
    if (event.button !== 0 || this.data().modelUrl) {
      return;
    }
    this.pointerOrigin.set({ x: event.clientX, y: event.clientY });
    (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
  }

  protected moveDrag(event: PointerEvent): void {
    if (this.data().modelUrl) return;
    const origin = this.pointerOrigin();
    if (!origin) {
      return;
    }
    this.tilt.set({
      x: clamp(event.clientX - origin.x, -18, 18),
      y: clamp(event.clientY - origin.y, -18, 18),
    });
  }

  protected endDrag(event: PointerEvent): void {
    this.pointerOrigin.set(null);
    (event.currentTarget as HTMLElement).releasePointerCapture?.(event.pointerId);
  }

  protected resetTilt(): void {
    this.tilt.set({ x: 0, y: 0 });
  }
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}
