import { InjectionToken } from '@angular/core';

import { Artifact, GalleryDisplayItem } from '../models';

export interface ArtifactRepository {
  listArtifacts(): Promise<readonly Artifact[]>;
  refreshArtifacts(): Promise<readonly Artifact[]>;
  getArtifact(id: string): Promise<Artifact | null>;
  listDisplayItems(): Promise<readonly GalleryDisplayItem[]>;
}

export const ARTIFACT_REPOSITORY = new InjectionToken<ArtifactRepository>('ArtifactRepository');
