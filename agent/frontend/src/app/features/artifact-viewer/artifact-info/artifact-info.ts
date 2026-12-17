import { DatePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { NgIcon } from '@ng-icons/core';
import { lucideDownload, lucidePrinter } from '@ng-icons/lucide';

import { SegmentedControlComponent, SegmentedControlOption } from '../../../shared/components';
import { ArtifactPreviewTarget, ArtifactViewerData } from '../artifact-viewer-data';

type PreviewDimension = '3d' | '2d';

const PREVIEW_OPTIONS: readonly SegmentedControlOption[] = [
  { value: '2d', label: '2D 图纸' },
  { value: '3d', label: '3D 预览' },
];

@Component({
  selector: 'pv-artifact-info',
  imports: [DatePipe, NgIcon, SegmentedControlComponent],
  templateUrl: './artifact-info.html',
  styleUrl: './artifact-info.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ArtifactInfoComponent {
  readonly data = input.required<ArtifactViewerData>();
  readonly fileActionsEnabled = input(false);
  readonly printRequested = output<ArtifactPreviewTarget>();

  protected readonly previewOptions = PREVIEW_OPTIONS;
  protected readonly printIcon = lucidePrinter;
  protected readonly downloadIcon = lucideDownload;
  protected readonly previewDimension = signal<PreviewDimension>('3d');
  protected readonly previewImage = computed(() =>
    this.previewDimension() === '3d' ? this.data().modelImage : this.data().blueprintImage,
  );
  protected readonly previewAlt = computed(() =>
    this.previewDimension() === '3d' ? this.data().modelAlt : this.data().blueprintAlt,
  );
  protected readonly materialRecommendation = computed(() =>
    this.data()
      .materials.map((material) => material.value)
      .join(' / '),
  );
  protected readonly difficultyStars = computed(() =>
    Array.from({ length: 5 }, (_, index) => index < this.data().difficulty),
  );

  protected selectPreview(value: string): void {
    if (value === '2d' || value === '3d') {
      this.previewDimension.set(value);
    }
  }
}
