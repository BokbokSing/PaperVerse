import { Proposal } from '../../core/models';
import { createProposalViewerData } from './proposal-viewer-data';

const PROPOSAL: Proposal = {
  id: 'proposal-test-b',
  label: 'B',
  title: '测试方案',
  activeRevisionIndex: 1,
  revisions: [
    {
      id: 'revision-0',
      image: '/old.png',
      imageAlt: '旧方案',
      manufacturability: 75,
      recommendedStructure: '旧结构',
      structureDetail: '旧说明',
      riskLabel: '中风险',
      riskDetail: '旧风险',
      summary: '旧摘要',
    },
    {
      id: 'revision-1',
      image: '/active.png',
      imageAlt: '当前方案',
      manufacturability: 96,
      recommendedStructure: '六面对称展开',
      structureDetail: '折线适中',
      riskLabel: '低风险',
      riskDetail: '底部对齐',
      summary: '当前摘要',
    },
  ],
};

describe('createProposalViewerData', () => {
  it('maps the active proposal revision into the reusable artifact contract', () => {
    const data = createProposalViewerData(PROPOSAL);

    expect(data.id).toBe('proposal-test-b');
    expect(data.title).toBe('方案 B');
    expect(data.referenceImage).toBe('/active.png');
    expect(data.manufacturability).toBe(96);
    expect(data.summary).toContain('六面对称展开');
    expect(data.partMap.parts.map((part) => part.id)).toEqual([
      'proposal-body',
      'proposal-leaf',
      'proposal-tab',
    ]);
  });
});
