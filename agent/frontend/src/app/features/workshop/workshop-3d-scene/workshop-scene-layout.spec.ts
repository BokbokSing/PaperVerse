import { AgentTask } from '../../../core/models';
import { MAX_VISIBLE_WORKSHOP_AGENTS, WorkshopSceneLayoutAllocator } from './workshop-scene-layout';

function task(id: string, category: AgentTask['category'], status: AgentTask['status']): AgentTask {
  return {
    id,
    name: id,
    category,
    stage: 'structure',
    status,
    progress: 0,
    currentTask: id,
    summary: id,
    logs: [],
    scenePosition: { x: 50, y: 50 },
    animationState:
      status === 'working' ? (category === 'document' ? 'typing' : 'crafting') : 'idle',
    capabilities: [],
  };
}

describe('WorkshopSceneLayoutAllocator', () => {
  it('assigns document and making agents to their matching work zones', () => {
    const allocator = new WorkshopSceneLayoutAllocator();
    const placements = allocator.update('session-a', [
      task('document-agent', 'document', 'working'),
      task('making-agent', 'making', 'blocked'),
      task('waiting-agent', 'document', 'waiting'),
      task('complete-agent', 'making', 'complete'),
    ]);

    expect(placements.find((item) => item.agentId === 'document-agent')?.zone).toBe(
      'document-work',
    );
    expect(placements.find((item) => item.agentId === 'making-agent')?.zone).toBe('making-work');
    expect(placements.find((item) => item.agentId === 'waiting-agent')?.zone).toBe(
      'document-waiting',
    );
    expect(placements.find((item) => item.agentId === 'complete-agent')?.zone).toBe('complete');
  });

  it('keeps existing agents in stable slots when another agent is added', () => {
    const allocator = new WorkshopSceneLayoutAllocator();
    const initial = allocator.update('session-a', [
      task('agent-b', 'document', 'waiting'),
      task('agent-c', 'document', 'waiting'),
    ]);
    const updated = allocator.update('session-a', [
      task('agent-a', 'document', 'waiting'),
      task('agent-b', 'document', 'waiting'),
      task('agent-c', 'document', 'waiting'),
    ]);

    expect(updated.find((item) => item.agentId === 'agent-b')?.id).toBe(
      initial.find((item) => item.agentId === 'agent-b')?.id,
    );
    expect(updated.find((item) => item.agentId === 'agent-c')?.id).toBe(
      initial.find((item) => item.agentId === 'agent-c')?.id,
    );
    expect(new Set(updated.map((item) => item.id)).size).toBe(3);
  });

  it('uses the session and Agent ids together when choosing a stable slot', () => {
    const allocator = new WorkshopSceneLayoutAllocator();
    const agent = task('document-agent', 'document', 'waiting');

    const firstSessionSlot = allocator.update('session-a', [agent])[0].id;
    const secondSessionSlot = allocator.update('session-b', [agent])[0].id;

    expect(firstSessionSlot).not.toBe(secondSessionSlot);
  });

  it('supports up to ten visible agents without overlapping slots', () => {
    const allocator = new WorkshopSceneLayoutAllocator();
    const tasks = Array.from({ length: 12 }, (_, index) =>
      task(`making-agent-${index}`, 'making', 'working'),
    );
    const placements = allocator.update('session-a', tasks);

    expect(placements).toHaveLength(MAX_VISIBLE_WORKSHOP_AGENTS);
    expect(new Set(placements.map((item) => item.id)).size).toBe(MAX_VISIBLE_WORKSHOP_AGENTS);
  });
});
