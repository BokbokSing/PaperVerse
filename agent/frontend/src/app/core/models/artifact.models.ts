import { IsoTimestamp, PercentPoint } from './common.models';

export interface ArtifactPart {
  readonly id: string;
  readonly label: string;
  readonly modelHotspot: PercentPoint;
  readonly blueprintHotspot: PercentPoint;
  readonly highlightColor: string;
}

export interface ArtifactPartMap {
  readonly defaultPartId: string;
  readonly parts: readonly ArtifactPart[];
}

export interface ArtifactMaterial {
  readonly label: string;
  readonly value: string;
}

export interface ArtifactGalleryPlacement {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly rotation: number;
  readonly layer: number;
}

export interface GalleryDisplayItem {
  readonly id: string;
  readonly image: string;
  readonly alt: string;
  readonly galleryPlacement: ArtifactGalleryPlacement;
}

export interface Artifact {
  readonly id: string;
  readonly title: string;
  readonly titleEn: string;
  readonly status: 'complete';
  readonly thumbnail: string;
  readonly modelImage: string;
  readonly modelUrl?: string;
  readonly blueprintImage: string;
  readonly modelDownload: string;
  readonly blueprintDownload: string;
  readonly difficulty: number;
  readonly estimatedMinutes: number;
  readonly completedAt: IsoTimestamp;
  readonly description: string;
  readonly summary: string;
  readonly blueprintTitle?: string;
  readonly blueprintMeta?: string;
  readonly statusLabel?: string;
  readonly materials: readonly ArtifactMaterial[];
  readonly manufacturability: number;
  readonly manufacturabilityLabel: string;
  readonly partMap: ArtifactPartMap;
  readonly galleryPlacement: ArtifactGalleryPlacement;
  readonly isInteractive: boolean;
  readonly isUnread: boolean;
}
