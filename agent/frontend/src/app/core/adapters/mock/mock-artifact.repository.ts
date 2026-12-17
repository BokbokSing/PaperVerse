import { Injectable } from '@angular/core';

import { Artifact, GalleryDisplayItem } from '../../models';
import { ArtifactRepository } from '../../ports';
import { cloneValue } from '../../utilities/clone';
import {
  GALLERY_DISPLAY_ITEMS,
  HISTORICAL_ARTIFACTS,
} from '../../../mocks/fixtures/artifact.fixtures';

@Injectable()
export class MockArtifactRepository implements ArtifactRepository {
  async listArtifacts(): Promise<readonly Artifact[]> {
    return cloneValue(HISTORICAL_ARTIFACTS);
  }

  async refreshArtifacts(): Promise<readonly Artifact[]> {
    return this.listArtifacts();
  }

  async getArtifact(id: string): Promise<Artifact | null> {
    return cloneValue(HISTORICAL_ARTIFACTS.find((artifact) => artifact.id === id) ?? null);
  }

  async listDisplayItems(): Promise<readonly GalleryDisplayItem[]> {
    return cloneValue(GALLERY_DISPLAY_ITEMS);
  }
}
