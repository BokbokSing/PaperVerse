import { AgentCategory, AgentStatus, AgentTask } from '../../../core/models';

export const MAX_VISIBLE_WORKSHOP_AGENTS = 10;

export type WorkshopAgentPose = 'stand' | 'sit';
export type WorkshopSceneZone =
  'document-work' | 'making-work' | 'document-waiting' | 'making-waiting' | 'complete';

export interface WorkshopScenePoint {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface WorkshopSceneSlot {
  readonly id: string;
  readonly zone: WorkshopSceneZone;
  readonly position: WorkshopScenePoint;
  readonly rotationY: number;
  readonly pose: WorkshopAgentPose;
  readonly overflow: boolean;
}

export interface WorkshopAgentPlacement extends WorkshopSceneSlot {
  readonly agentId: string;
}

const DOCUMENT_WORK_SLOTS: readonly WorkshopSceneSlot[] = [
  slot('document-work-1', 'document-work', -0.2, 0.01, 0.02, Math.PI, 'sit'),
  slot('document-work-2', 'document-work', 0.66, 0.01, 0.02, Math.PI, 'sit'),
  slot('document-work-3', 'document-work', -0.2, 0.01, 0.93, Math.PI, 'sit'),
  slot('document-work-4', 'document-work', 0.66, 0.01, 0.93, Math.PI, 'sit'),
  slot('document-overflow-1', 'document-work', 0.12, 0.01, 1.18, -2.55, 'stand', true),
  slot('document-overflow-2', 'document-work', 0.48, 0.01, 1.2, -2.75, 'stand', true),
  slot('document-overflow-3', 'document-work', 0.84, 0.01, 1.18, -2.95, 'stand', true),
  slot('document-overflow-4', 'document-work', 0.98, 0.01, 0.93, -Math.PI / 2, 'stand', true),
  slot('document-overflow-5', 'document-work', 1.02, 0.01, 0.5, -Math.PI / 2, 'stand', true),
  slot('document-overflow-6', 'document-work', 1.02, 0.01, 0.08, -Math.PI / 2, 'stand', true),
];

export const WORKSHOP_FIXED_CHAIR_SLOTS: readonly WorkshopSceneSlot[] = DOCUMENT_WORK_SLOTS.slice(
  0,
  4,
);

const MAKING_WORK_SLOTS: readonly WorkshopSceneSlot[] = [
  slot('making-work-1', 'making-work', 1.55, 0.01, 1.02, Math.PI, 'stand'),
  slot('making-work-2', 'making-work', 1.9, 0.01, 1.05, Math.PI, 'stand'),
  slot('making-work-3', 'making-work', 2.25, 0.01, 1.02, Math.PI, 'stand'),
  slot('making-work-4', 'making-work', 2.56, 0.01, 0.58, -Math.PI / 2, 'stand'),
  slot('making-work-5', 'making-work', 2.56, 0.01, 0.12, -Math.PI / 2, 'stand'),
  slot('making-work-6', 'making-work', 2.5, 0.01, -0.36, -Math.PI / 2, 'stand'),
  slot('making-overflow-1', 'making-work', 2.18, 0.01, -0.66, 0, 'stand', true),
  slot('making-overflow-2', 'making-work', 1.82, 0.01, -0.66, 0, 'stand', true),
  slot('making-overflow-3', 'making-work', 1.46, 0.01, -0.66, 0, 'stand', true),
  slot('making-overflow-4', 'making-work', 1.2, 0.01, -0.42, Math.PI / 2, 'stand', true),
];

const DOCUMENT_WAITING_SLOTS: readonly WorkshopSceneSlot[] = Array.from(
  { length: MAX_VISIBLE_WORKSHOP_AGENTS },
  (_, index) => {
    const row = Math.floor(index / 5);
    const column = index % 5;
    return slot(
      `document-waiting-${index + 1}`,
      'document-waiting',
      -0.22 + column * 0.25,
      0.01,
      1.2 + row * 0.24,
      Math.PI,
      'sit',
      index >= 5,
    );
  },
);

const MAKING_WAITING_SLOTS: readonly WorkshopSceneSlot[] = Array.from(
  { length: MAX_VISIBLE_WORKSHOP_AGENTS },
  (_, index) => {
    const row = Math.floor(index / 5);
    const column = index % 5;
    return slot(
      `making-waiting-${index + 1}`,
      'making-waiting',
      1.62 + column * 0.27,
      0.01,
      1.24 + row * 0.24,
      Math.PI,
      'sit',
      index >= 5,
    );
  },
);

const COMPLETE_SLOTS: readonly WorkshopSceneSlot[] = Array.from(
  { length: MAX_VISIBLE_WORKSHOP_AGENTS },
  (_, index) => {
    const row = Math.floor(index / 5);
    const column = index % 5;
    return slot(
      `complete-${index + 1}`,
      'complete',
      0.12 + column * 0.47,
      0.01,
      -0.82 + row * 0.22,
      0,
      'stand',
      index >= 5,
    );
  },
);

const SLOT_GROUPS: Readonly<Record<WorkshopSceneZone, readonly WorkshopSceneSlot[]>> = {
  'document-work': DOCUMENT_WORK_SLOTS,
  'making-work': MAKING_WORK_SLOTS,
  'document-waiting': DOCUMENT_WAITING_SLOTS,
  'making-waiting': MAKING_WAITING_SLOTS,
  complete: COMPLETE_SLOTS,
};

export const WORKSHOP_ENTRY_POINT: WorkshopScenePoint = { x: 2.88, y: 0.01, z: 1.52 };

export const WORKSHOP_ZONE_WAYPOINTS: Readonly<Record<WorkshopSceneZone, WorkshopScenePoint>> = {
  'document-work': { x: 0.85, y: 0.01, z: 1.12 },
  'making-work': { x: 2.48, y: 0.01, z: 1.05 },
  'document-waiting': { x: 0.9, y: 0.01, z: 1.38 },
  'making-waiting': { x: 2.38, y: 0.01, z: 1.4 },
  complete: { x: 1.18, y: 0.01, z: -0.62 },
};

function slot(
  id: string,
  zone: WorkshopSceneZone,
  x: number,
  y: number,
  z: number,
  rotationY: number,
  pose: WorkshopAgentPose,
  overflow = false,
): WorkshopSceneSlot {
  return { id, zone, position: { x, y, z }, rotationY, pose, overflow };
}

function targetZone(category: AgentCategory, status: AgentStatus): WorkshopSceneZone {
  if (status === 'complete') {
    return 'complete';
  }
  if (status === 'working' || status === 'blocked') {
    return category === 'document' ? 'document-work' : 'making-work';
  }
  return category === 'document' ? 'document-waiting' : 'making-waiting';
}

function stableHash(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export class WorkshopSceneLayoutAllocator {
  private readonly slotByAgentId = new Map<string, string>();
  private currentSessionId: string | null = null;

  update(sessionId: string, tasks: readonly AgentTask[]): readonly WorkshopAgentPlacement[] {
    if (this.currentSessionId !== sessionId) {
      this.slotByAgentId.clear();
      this.currentSessionId = sessionId;
    }
    const visibleTasks = tasks.slice(0, MAX_VISIBLE_WORKSHOP_AGENTS);
    const visibleIds = new Set(visibleTasks.map((task) => task.id));
    for (const agentId of this.slotByAgentId.keys()) {
      if (!visibleIds.has(agentId)) {
        this.slotByAgentId.delete(agentId);
      }
    }

    const usedSlotIds = new Set<string>();
    for (const task of visibleTasks) {
      const previousSlotId = this.slotByAgentId.get(task.id);
      const zone = targetZone(task.category, task.status);
      if (previousSlotId && SLOT_GROUPS[zone].some((slotItem) => slotItem.id === previousSlotId)) {
        usedSlotIds.add(previousSlotId);
      } else {
        this.slotByAgentId.delete(task.id);
      }
    }

    for (const task of visibleTasks) {
      if (this.slotByAgentId.has(task.id)) {
        continue;
      }
      const zone = targetZone(task.category, task.status);
      const candidates = SLOT_GROUPS[zone];
      const startIndex = stableHash(`${sessionId}:${task.id}`) % candidates.length;
      const available = Array.from({ length: candidates.length }, (_, offset) => {
        return candidates[(startIndex + offset) % candidates.length];
      }).find((candidate) => !usedSlotIds.has(candidate.id));
      const selected = available ?? candidates.find((candidate) => !usedSlotIds.has(candidate.id));
      if (selected) {
        this.slotByAgentId.set(task.id, selected.id);
        usedSlotIds.add(selected.id);
      }
    }

    return visibleTasks.flatMap((task) => {
      const zone = targetZone(task.category, task.status);
      const assignedSlotId = this.slotByAgentId.get(task.id);
      const assignedSlot = SLOT_GROUPS[zone].find((slotItem) => slotItem.id === assignedSlotId);
      return assignedSlot ? [{ ...assignedSlot, agentId: task.id }] : [];
    });
  }

  clear(): void {
    this.slotByAgentId.clear();
    this.currentSessionId = null;
  }
}
