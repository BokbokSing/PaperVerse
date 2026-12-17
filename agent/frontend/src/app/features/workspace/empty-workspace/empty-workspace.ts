import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideCpu, lucideImage, lucideSparkles } from '@ng-icons/lucide';
import type { ManufacturingRoute } from '../../../core/models';

export type EmptyWorkspaceMode = 'global' | 'project';
export interface ProjectCreationRequest {
  readonly prompt: string;
  readonly manufacturingRoute: ManufacturingRoute;
  readonly includeCrossViewCartoon: boolean;
}

@Component({
  selector: 'pv-empty-workspace',
  imports: [NgIcon],
  templateUrl: './empty-workspace.html',
  styleUrl: './empty-workspace.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class EmptyWorkspaceComponent {
  readonly mode = input<EmptyWorkspaceMode>('global');
  readonly referenceFileName = input<string | null>(null);
  readonly busy = input(false);

  readonly createRequested = output<ProjectCreationRequest>();
  readonly imageRequested = output<HTMLElement>();

  protected readonly prompt = signal('');
  protected readonly manufacturingRoute = signal<ManufacturingRoute>('template');
  protected readonly includeCrossViewCartoon = signal(false);
  protected readonly canCreate = computed(
    () => !this.busy() && (this.prompt().trim().length > 0 || this.referenceFileName() !== null),
  );
  protected readonly uploadIcon = lucideImage;
  protected readonly sparklesIcon = lucideSparkles;
  protected readonly cpuIcon = lucideCpu;

  protected updatePrompt(event: Event): void {
    this.prompt.set((event.target as HTMLTextAreaElement).value);
  }

  protected selectRoute(event: Event): void {
    const route = (event.target as HTMLInputElement).value as ManufacturingRoute;
    this.manufacturingRoute.set(route);
    if (route === 'house_v22') this.includeCrossViewCartoon.set(false);
  }

  protected toggleCrossViewCartoon(event: Event): void {
    this.includeCrossViewCartoon.set((event.target as HTMLInputElement).checked);
  }

  protected create(): void {
    if (!this.canCreate()) return;
    const prompt = this.prompt().trim() || `根据参考图 ${this.referenceFileName()} 生成可打印、可剪裁、可拼装的低多边形纸模。`;
    this.createRequested.emit({
      prompt,
      manufacturingRoute: this.manufacturingRoute(),
      includeCrossViewCartoon: this.includeCrossViewCartoon(),
    });
  }
}
