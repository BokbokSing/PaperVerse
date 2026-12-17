import { resolveMockChat } from './chat-rules';

describe('resolveMockChat', () => {
  it('routes one message to every matching structured note without duplicates', () => {
    const result = resolveMockChat('叶片再简单一点，并改用更厚的铜版纸。');

    expect(result.updates.map((update) => update.kind)).toEqual(['simplification', 'material']);
    expect(result.reply).toContain('简化建议');
    expect(result.reply).toContain('材料参数');
  });

  it('updates both goal and summary for an apple display target', () => {
    expect(
      resolveMockChat('目标是做一个苹果桌面摆件').updates.map((update) => update.kind),
    ).toEqual(['goal', 'summary']);
  });

  it('returns a conversational reply without forcing a note update for unmatched text', () => {
    const result = resolveMockChat('我想再想一会儿');

    expect(result.updates).toEqual([]);
    expect(result.reply).toContain('保留在对话上下文');
  });
});
