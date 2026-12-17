import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';

import { Artifact, GalleryDisplayItem } from '../../../core/models';
import { GlbThumbnailComponent } from '../glb-thumbnail/glb-thumbnail';

export interface GalleryArtifactOpenRequest {
  readonly artifactId: string;
  readonly trigger: HTMLElement;
}

@Component({
  selector: 'pv-gallery-collection',
  imports: [GlbThumbnailComponent],
  templateUrl: './gallery-collection.html',
  styleUrl: './gallery-collection.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GalleryCollectionComponent {
  readonly artifacts = input.required<readonly Artifact[]>();
  readonly displayItems = input.required<readonly GalleryDisplayItem[]>();
  readonly artifactSelected = output<GalleryArtifactOpenRequest>();

  protected openArtifact(artifactId: string, event: MouseEvent): void {
    this.artifactSelected.emit({
      artifactId,
      trigger: event.currentTarget as HTMLElement,
    });
  }
}
