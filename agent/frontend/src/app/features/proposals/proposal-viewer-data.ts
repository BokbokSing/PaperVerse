import { ArtifactPartMap, Proposal } from '../../core/models';
import { ArtifactViewerData } from '../artifact-viewer/artifact-viewer-data';

const PROPOSAL_PART_MAP: ArtifactPartMap = {
  defaultPartId: 'proposal-body',
  parts: [
    {
      id: 'proposal-body',
      label: '主体折面',
      modelHotspot: { x: 52, y: 55 },
      blueprintHotspot: { x: 50, y: 48 },
      highlightColor: 'var(--pv-color-accent-600)',
    },
    {
      id: 'proposal-leaf',
      label: '叶片',
      modelHotspot: { x: 44, y: 25 },
      blueprintHotspot: { x: 72, y: 23 },
      highlightColor: 'var(--pv-color-mint-300)',
    },
    {
      id: 'proposal-tab',
      label: '卡榫',
      modelHotspot: { x: 66, y: 61 },
      blueprintHotspot: { x: 77, y: 57 },
      highlightColor: 'var(--pv-color-paper-yellow)',
    },
  ],
};

export function createProposalViewerData(proposal: Proposal): ArtifactViewerData {
  const revision = proposal.revisions[proposal.activeRevisionIndex] ?? proposal.revisions[0];
  return {
    id: proposal.id,
    eyebrow: '方案预览 / 结构确认',
    title: `方案 ${proposal.label}`,
    titleEn: proposal.title,
    modelImage: '/assets/downloads/paperverse-apple-model.png',
    modelAlt: `方案 ${proposal.label} 苹果纸模立体预览`,
    modelDownload: '/assets/downloads/paperverse-apple-model.png',
    blueprintImage: '/assets/downloads/paperverse-apple-blueprint.png',
    blueprintAlt: `方案 ${proposal.label} 苹果纸模展开图`,
    blueprintDownload: '/assets/downloads/paperverse-apple-blueprint.png',
    referenceImage: revision.image,
    summary: `${revision.recommendedStructure} · ${revision.riskLabel} · ${revision.manufacturability}% 可制作性`,
    profileLabel: '方案说明 PROPOSAL PROFILE',
    description: `${revision.summary}${revision.structureDetail}；${revision.riskDetail}。`,
    blueprintTitle: '立体六面展开图（适配A4规格）',
    blueprintMeta: '对称展开 / 折线预标 / 卡榫拼接',
    materials: [
      { label: '纸张', value: '160-200g 卡纸' },
      { label: '打印', value: '彩色双面打印' },
      { label: '连接', value: '卡榫与分段粘合' },
    ],
    difficulty: revision.manufacturability >= 90 ? 2 : 3,
    estimatedMinutes: revision.manufacturability >= 90 ? 45 : 60,
    statusLabel: `候选方案 ${proposal.label} · ${revision.riskLabel}`,
    manufacturability: revision.manufacturability,
    manufacturabilityLabel: revision.manufacturability >= 90 ? '极易拼接' : '可稳定制作',
    partMap: PROPOSAL_PART_MAP,
  };
}
