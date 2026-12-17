import { Injectable } from '@angular/core';

import { AgentStatus, AgentTask, AgentWorkRecord, AgentWorkRecordStatus } from '../../models';
import { AgentWorkRecordGateway } from '../../ports';
import { cloneValue } from '../../utilities/clone';
import { DEMO_SESSIONS } from '../../../mocks/fixtures/workspace.fixtures';

const FETCHED_AT = '2026-07-20T05:30:00.000Z';

function recordStatus(status: AgentStatus): AgentWorkRecordStatus {
  const statuses: Record<AgentStatus, AgentWorkRecordStatus> = {
    waiting: 'queued',
    working: 'running',
    complete: 'complete',
    blocked: 'failed',
  };
  return statuses[status];
}

function buildRecord(sessionId: string, task: AgentTask): AgentWorkRecord {
  const isComplete = task.status === 'complete';
  const isBlocked = task.status === 'blocked';

  return {
    sessionId,
    agentId: task.id,
    fetchedAt: FETCHED_AT,
    entries: [
      {
        id: `work-record-${sessionId}-${task.id}`,
        stage: task.stage,
        status: recordStatus(task.status),
        startedAt: task.status === 'waiting' ? undefined : '2026-07-20T05:12:00.000Z',
        completedAt: isComplete ? '2026-07-20T05:18:00.000Z' : undefined,
        durationMs: isComplete ? 360_000 : task.status === 'working' ? 248_000 : undefined,
        input: task.summary,
        output: isComplete ? task.currentTask : undefined,
        artifacts: isComplete
          ? [
              {
                id: `artifact-${task.id}`,
                label: `${task.name}阶段结果`,
                kind: task.category === 'making' ? 'model' : 'analysis',
              },
            ]
          : [],
        error: isBlocked ? '当前任务需要人工检查输入后才能继续。' : undefined,
        nextStep:
          task.status === 'waiting'
            ? '等待上游 Agent 完成并接收输入。'
            : task.status === 'working'
              ? '完成当前检查后提交阶段结果。'
              : isBlocked
                ? '修正输入并重试当前阶段。'
                : '阶段结果已交给下游 Agent。',
      },
    ],
  };
}

@Injectable()
export class MockAgentWorkRecordGateway implements AgentWorkRecordGateway {
  async getRecord(sessionId: string, agentId: string): Promise<AgentWorkRecord | null> {
    const task = DEMO_SESSIONS.find((session) => session.id === sessionId)?.agentTasks.find(
      (candidate) => candidate.id === agentId,
    );
    return task ? cloneValue(buildRecord(sessionId, task)) : null;
  }
}
