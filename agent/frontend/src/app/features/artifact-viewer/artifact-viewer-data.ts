import { ArtifactMaterial, ArtifactPartMap, IsoTimestamp } from '../../core/models';

export type ArtifactPreviewTarget = 'model' | 'blueprint';

export interface ArtifactViewerData {
  readonly id: string;
  readonly eyebrow: string;
  readonly title: string;
  readonly titleEn: string;
  readonly modelImage: string;
  readonly modelUrl?: string;
  readonly modelAlt: string;
  readonly modelDownload: string;
  readonly blueprintImage: string;
  readonly blueprintAlt: string;
  readonly blueprintDownload: string;
  readonly referenceImage?: string;
  readonly summary: string;
  readonly profileLabel: string;
  readonly description: string;
  readonly blueprintTitle: string;
  readonly blueprintMeta: string;
  readonly materials: readonly ArtifactMaterial[];
  readonly difficulty: number;
  readonly estimatedMinutes: number;
  readonly completedAt?: IsoTimestamp;
  readonly statusLabel: string;
  readonly manufacturability: number;
  readonly manufacturabilityLabel: string;
  readonly partMap: ArtifactPartMap;
}
