import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  input,
  output,
  signal,
  untracked,
} from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideCheck, lucideRefreshCw, lucideShare2, lucideX } from '@ng-icons/lucide';

import { ArtifactViewerContext, ArtifactViewerMode } from '../../core/models';
import {
  IconButtonComponent,
  SegmentedControlComponent,
  SegmentedControlOption,
} from '../../shared/components';
import { ArtifactInfoComponent } from './artifact-info/artifact-info';
import { ArtifactPreviewTarget, ArtifactViewerData } from './artifact-viewer-data';
import { LinkedPreviewComponent } from './linked-preview/linked-preview';

const VIEWER_MODES: readonly SegmentedControlOption[] = [
  { value: 'sync', label: '同步模式' },
  { value: 'info', label: '信息模式' },
];

@Component({
  selector: 'pv-artifact-viewer',
  imports: [
    ArtifactInfoComponent,
    IconButtonComponent,
    LinkedPreviewComponent,
    NgIcon,
    SegmentedControlComponent,
  ],
  templateUrl: './artifact-viewer.html',
  styleUrl: './artifact-viewer.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ArtifactViewerComponent {
  readonly data = input.required<ArtifactViewerData>();
  readonly context = input<ArtifactViewerContext>('proposal');
  readonly mode = input<ArtifactViewerMode>('sync');
  readonly busy = input(false);

  readonly closeRequested = output<void>();
  readonly modeChange = output<ArtifactViewerMode>();
  readonly continueOptimization = output<void>();
  readonly confirmRequested = output<void>();
  readonly shareRequested = output<void>();
  readonly remakeRequested = output<void>();
  readonly printRequested = output<ArtifactPreviewTarget>();
  readonly allArtifactsRequested = output<HTMLElement>();

  protected readonly modeOptions = VIEWER_MODES;
  protected readonly closeIcon = lucideX;
  protected readonly confirmIcon = lucideCheck;
  protected readonly refreshIcon = lucideRefreshCw;
  protected readonly shareIcon = lucideShare2;
  protected readonly closeLabel = computed(() =>
    this.context() === 'gallery' ? '关闭作品详情' : '关闭方案预览',
  );
  protected readonly selectedPartId = signal('');
  protected readonly fileActionsEnabled = computed(() => this.context() === 'gallery');

  constructor() {
    effect(() => {
      const data = this.data();
      untracked(() => this.selectedPartId.set(data.partMap.defaultPartId));
    });
  }

  protected selectMode(value: string): void {
    if (value === 'sync' || value === 'info') {
      this.modeChange.emit(value);
    }
  }

  protected requestAllArtifacts(event: MouseEvent): void {
    this.allArtifactsRequested.emit(event.currentTarget as HTMLElement);
  }
}
