import { AgentLog, AgentTask, CreationSession, WorkflowAdvanceResult } from '../../core/models';

const CONFIRMED_AT = '2026-07-18T09:30:00.000Z';

function appendUniqueLog(task: AgentTask, log: AgentLog): readonly AgentLog[] {
  return task.logs.some((existing) => existing.id === log.id) ? task.logs : [...task.logs, log];
}

export function advanceWorkflowAfterConfirmation(
  session: CreationSession,
  proposalId: string,
): WorkflowAdvanceResult {
  const proposal = session.proposals.find((candidate) => candidate.id === proposalId);
  if (!proposal) {
    throw new Error(`Unknown proposal "${proposalId}" for session "${session.id}".`);
  }

  const agentTasks = session.agentTasks.map((task): AgentTask => {
    if (task.stage === 'intent' || task.stage === 'vision') {
      return { ...task, status: 'complete', progress: 100, animationState: 'idle' };
    }

    if (task.stage === 'structure') {
      const log: AgentLog = {
        id: `log-${task.id}-confirmed-${proposalId}`,
        timestamp: CONFIRMED_AT,
        message: `用户已确认方案 ${proposal.label}，结构方案锁定。`,
        level: 'success',
      };
      return {
        ...task,
        status: 'complete',
        progress: 100,
        currentTask: '结构方案已确认',
        summary: `方案 ${proposal.label} 已通过结构确认`,
        animationState: 'idle',
        logs: appendUniqueLog(task, log),
      };
    }

    if (task.stage === 'unfold') {
      const log: AgentLog = {
        id: `log-${task.id}-started-${proposalId}`,
        timestamp: CONFIRMED_AT,
        message: '用户已确认结构方案，开始生成展开图。',
        level: 'info',
      };
      return {
        ...task,
        status: 'working',
        progress: Math.max(task.progress, 24),
        currentTask: '正在生成 A4 展开图...',
        summary: '正在计算六面对称展开与卡榫位置',
        animationState: task.category === 'making' ? 'crafting' : 'typing',
        logs: appendUniqueLog(task, log),
      };
    }

    return task;
  });

  return {
    agentTasks,
    stage: 'unfold',
    sessionStatus: 'in-progress',
    assistantMessage: `方案 ${proposal.label} 已确认为最终结构。Structure 已完成，Unfold Agent 正在生成展开图。`,
    hasStatusUpdate: true,
  };
}
