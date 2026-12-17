import { advanceProposalRevision } from '../rules/proposal-rules';
import { advanceWorkflowAfterConfirmation } from '../rules/workflow-rules';
import { HISTORICAL_ARTIFACTS } from './artifact.fixtures';
import { CURRENT_USER } from './user.fixtures';
import { APPLE_SESSION_ID, DEMO_SESSIONS } from './workspace.fixtures';

describe('Paperverse fixtures', () => {
  it('provides three stable, structurally independent sessions', () => {
    expect(DEMO_SESSIONS).toHaveLength(3);
    expect(new Set(DEMO_SESSIONS.map((session) => session.id)).size).toBe(3);

    const apple = DEMO_SESSIONS.find((session) => session.id === APPLE_SESSION_ID)!;
    expect(apple.notes).toHaveLength(6);
    expect(apple.proposals).toHaveLength(2);
    expect(apple.agentTasks).toHaveLength(7);
    expect(apple.messages.length).toBeGreaterThan(3);
    expect(DEMO_SESSIONS.map((session) => session.title)).toEqual([
      '简单苹果纸模创作',
      '仓鼠纸模制作',
      '几何纸模小屋',
    ]);
    expect(DEMO_SESSIONS[1].finalProposalId).not.toBe(apple.finalProposalId);
  });

  it('keeps the active project, historical artifact, and user identity separate', () => {
    expect(HISTORICAL_ARTIFACTS).toHaveLength(4);
    expect(HISTORICAL_ARTIFACTS.map((artifact) => artifact.id)).toEqual([
      'artifact-banana',
      'artifact-cube-pair',
      'artifact-apple-simple',
      'artifact-apple-archive',
    ]);
    const archive = HISTORICAL_ARTIFACTS.at(-1)!;
    expect(archive.id).not.toBe(APPLE_SESSION_ID);
    expect(archive.isUnread).toBe(true);
    expect(HISTORICAL_ARTIFACTS.every((artifact) => artifact.isInteractive)).toBe(true);
    expect(CURRENT_USER.email).toBe('fiberball@paperverse.com');
  });

  it('uses globally unique stable IDs throughout every session fixture', () => {
    const nestedIds = DEMO_SESSIONS.flatMap((session) => [
      session.id,
      ...session.messages.map((message) => message.id),
      ...session.notes.map((note) => note.id),
      ...session.proposals.flatMap((proposal) => [
        proposal.id,
        ...proposal.revisions.map((revision) => revision.id),
      ]),
      ...session.agentTasks.flatMap((task) => [task.id, ...task.logs.map((log) => log.id)]),
    ]);

    expect(nestedIds.every((id) => id.length > 0)).toBe(true);
    expect(new Set(nestedIds).size).toBe(nestedIds.length);
  });

  it('cycles proposal revisions deterministically', () => {
    const proposal = DEMO_SESSIONS[0].proposals[0];
    const second = advanceProposalRevision(proposal);
    const firstAgain = advanceProposalRevision(second);

    expect(second.activeRevisionIndex).toBe(1);
    expect(firstAgain.activeRevisionIndex).toBe(0);
    expect(second.revisions).toEqual(proposal.revisions);
  });

  it('advances Structure and Unfold only after explicit confirmation', () => {
    const apple = DEMO_SESSIONS[0];
    const result = advanceWorkflowAfterConfirmation(apple, 'proposal-apple-b');
    const structure = result.agentTasks.find((task) => task.stage === 'structure');
    const unfold = result.agentTasks.find((task) => task.stage === 'unfold');

    expect(structure).toMatchObject({ status: 'complete', progress: 100 });
    expect(unfold).toMatchObject({
      category: 'making',
      status: 'working',
      progress: 24,
      animationState: 'crafting',
    });
    expect(unfold?.logs.at(-1)?.message).toContain('开始生成展开图');
    expect(result.hasStatusUpdate).toBe(true);
  });
});
