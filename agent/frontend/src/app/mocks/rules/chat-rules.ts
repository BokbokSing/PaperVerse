import { StructuredNoteUpdate, StructuredStickyNoteKind } from '../../core/models';

export interface MockChatResolution {
  readonly reply: string;
  readonly updates: readonly StructuredNoteUpdate[];
}

interface NoteRoute {
  readonly keywords: readonly string[];
  readonly updates: readonly Omit<StructuredNoteUpdate, 'reason'>[];
  readonly reason: string;
}

const NOTE_ROUTES: readonly NoteRoute[] = [
  {
    keywords: ['叶片', '简化', '简单'],
    updates: [
      {
        kind: 'simplification',
        content: '叶片采用单片折叠结构，茎部使用扁平插片，减少细节面和独立粘贴步骤。',
      },
    ],
    reason: '识别到简化与叶片相关要求',
  },
  {
    keywords: ['纸', '材料', '铜版纸', '厚'],
    updates: [
      {
        kind: 'material',
        content: '建议使用 160-180g 铜版纸；需要更挺括时可选 200g 白卡，并先测试卡榫宽度。',
      },
    ],
    reason: '识别到纸张与材料参数',
  },
  {
    keywords: ['步骤', '怎么做', '制作'],
    updates: [
      {
        kind: 'steps',
        content: '打印图纸、裁剪外轮廓、预折折线、试装主体、分段粘合，最后安装叶片和茎部。',
      },
    ],
    reason: '识别到制作流程问题',
  },
  {
    keywords: ['难度', '新手', '容易'],
    updates: [
      {
        kind: 'structure',
        content: '当前结构为 6 面对称展开，主要使用直线折叠，难度 ★★☆☆☆，适合新手。',
      },
    ],
    reason: '识别到难度与可制作性要求',
  },
  {
    keywords: ['苹果', '目标', '摆件'],
    updates: [
      {
        kind: 'goal',
        content: '制作一个结构简洁、容易手工完成的立体苹果纸模，可作为桌面摆件。',
      },
      {
        kind: 'summary',
        content: '核心目标是苹果造型、低难度、稳定站立，并保留清晰的叶片和茎部识别特征。',
      },
    ],
    reason: '识别到作品目标与使用场景',
  },
];

export function resolveMockChat(text: string): MockChatResolution {
  const normalized = text.trim().toLocaleLowerCase('zh-CN');
  if (normalized.includes('已添加参考图')) {
    return {
      reply:
        '参考图已读取。初步分析显示主体轮廓清晰，适合先提取主要折面，再用少量卡榫控制组装难度；我已把图像作为当前项目参考继续分析。',
      updates: [
        {
          kind: 'summary',
          content:
            '已绑定用户上传的参考图；后续方案以主体轮廓、主要折面和低难度卡榫结构为分析重点。',
          reason: '用户添加了新的项目参考图',
        },
      ],
    };
  }
  const updatesByKind = new Map<StructuredStickyNoteKind, StructuredNoteUpdate>();

  for (const route of NOTE_ROUTES) {
    if (
      !route.keywords.some((keyword) => normalized.includes(keyword.toLocaleLowerCase('zh-CN')))
    ) {
      continue;
    }
    for (const update of route.updates) {
      updatesByKind.set(update.kind, { ...update, reason: route.reason });
    }
  }

  const updates = [...updatesByKind.values()];
  if (updates.length === 0) {
    return {
      reply:
        '我已经记录这条补充。当前 mock 规则没有对应的结构化便利贴字段，我会先将它保留在对话上下文中。',
      updates,
    };
  }

  const labels: Record<StructuredStickyNoteKind, string> = {
    goal: '目标便利贴',
    summary: '需求摘要',
    material: '材料参数',
    structure: '结构分析',
    simplification: '简化建议',
    steps: '制作步骤',
  };
  const changedLabels = updates.map((update) => labels[update.kind]).join('、');
  return {
    reply: `我已根据您的补充重新整理需求。回复完成后将更新：${changedLabels}。`,
    updates,
  };
}
