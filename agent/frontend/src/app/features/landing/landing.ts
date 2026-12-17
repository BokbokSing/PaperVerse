import { DOCUMENT } from '@angular/common';
import { CdkDrag } from '@angular/cdk/drag-drop';
import {
  ChangeDetectionStrategy,
  Component,
  OnDestroy,
  inject,
  output,
  signal,
} from '@angular/core';

interface ConfettiPiece {
  readonly id: number;
  readonly tone: number;
  readonly x: number;
  readonly y: number;
  readonly rotation: number;
  readonly delay: number;
}

interface ConfettiBurst {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly pieces: readonly ConfettiPiece[];
}

@Component({
  selector: 'pv-landing',
  imports: [CdkDrag],
  templateUrl: './landing.html',
  styleUrl: './landing.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LandingComponent implements OnDestroy {
  readonly started = output<void>();
  protected readonly confettiBursts = signal<readonly ConfettiBurst[]>([]);
  private readonly document = inject(DOCUMENT);
  private readonly timers = new Map<number, number>();
  private burstId = 0;

  ngOnDestroy(): void {
    for (const timer of this.timers.values()) {
      this.document.defaultView?.clearTimeout(timer);
    }
    this.timers.clear();
  }

  protected celebrate(event: MouseEvent): void {
    const view = this.document.defaultView;
    const target = event.currentTarget as HTMLElement;
    const landing = target.closest<HTMLElement>('.landing');
    if (
      !view ||
      !landing ||
      (typeof view.matchMedia === 'function' &&
        view.matchMedia('(prefers-reduced-motion: reduce)').matches)
    ) {
      return;
    }

    const landingBox = landing.getBoundingClientRect();
    const targetBox = target.getBoundingClientRect();
    const x = (event.clientX || targetBox.left + targetBox.width / 2) - landingBox.left;
    const y = (event.clientY || targetBox.top + targetBox.height / 2) - landingBox.top;
    const id = ++this.burstId;
    const pieces = Array.from({ length: 28 }, (_, index): ConfettiPiece => {
      const angle = ((-170 + index * 6.1) * Math.PI) / 180;
      const distance = 85 + (index % 7) * 16;
      return {
        id: index,
        tone: index % 4,
        x: Math.round(Math.cos(angle) * distance),
        y: Math.round(Math.sin(angle) * distance + 110 + (index % 4) * 14),
        rotation: 180 + ((index * 79) % 260),
        delay: (index % 5) * 14,
      };
    });
    this.confettiBursts.update((bursts) => [...bursts, { id, x, y, pieces }]);
    const timer = view.setTimeout(() => {
      this.confettiBursts.update((bursts) => bursts.filter((burst) => burst.id !== id));
      this.timers.delete(id);
    }, 1100);
    this.timers.set(id, timer);
  }
}
