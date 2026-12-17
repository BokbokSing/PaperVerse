import { Artifact } from '../../core/models';
import { ArtifactViewerData } from '../artifact-viewer/artifact-viewer-data';

export function createGalleryViewerData(artifact: Artifact): ArtifactViewerData {
  return {
    id: artifact.id,
    eyebrow: '收藏集 / 3D 纸模型',
    title: artifact.title,
    titleEn: artifact.titleEn,
    modelImage: artifact.modelImage,
    modelUrl: artifact.modelUrl,
    modelAlt: `${artifact.title}纸模立体预览`,
    modelDownload: artifact.modelDownload,
    blueprintImage: artifact.blueprintImage,
    blueprintAlt: `${artifact.title}纸模展开图`,
    blueprintDownload: artifact.blueprintDownload,
    summary: artifact.summary,
    profileLabel: '模型介绍 MODEL PROFILE',
    description: artifact.description,
    blueprintTitle: artifact.blueprintTitle ?? '立体六面展开图（适配A4规格）',
    blueprintMeta: artifact.blueprintMeta ?? '对称展开 / 折线预标 / 卡榫拼接',
    materials: artifact.materials,
    difficulty: artifact.difficulty,
    estimatedMinutes: artifact.estimatedMinutes,
    completedAt: artifact.completedAt,
    statusLabel: artifact.statusLabel ?? '轻拖查看立体拼接细节',
    manufacturability: artifact.manufacturability,
    manufacturabilityLabel: artifact.manufacturabilityLabel,
    partMap: artifact.partMap,
  };
}
