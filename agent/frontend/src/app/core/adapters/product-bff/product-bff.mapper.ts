import { AgentTask, CoordinationSnapshot, CreationSession, WorkflowStage } from '../../models';
import { BffEvent, BffJob, BffProject, BffRun } from './product-bff.client';

const STAGE_MAP: Record<string, WorkflowStage> = {
  provide_object: 'intent',
  prepare_inputs: 'vision',
  reconstruct_3d: 'structure',
  inspect_3d: 'structure',
  abstract_parts: 'structure',
  design_connectors: 'structure',
  test_fit: 'quality',
  generate_cut_plan: 'unfold',
  unfold: 'unfold',
  texture: 'texture',
  quality_review: 'quality',
  package: 'assembly',
  print_assemble: 'assembly',
};

const TOOL_LABELS: Record<string, string> = {
  'system.preflight': '系统检查',
  'media.prepare_views': '整理参考图',
  'media.prepare_text_views': '生成多视图参考',
  'image.cross_view_cartoon_five': '生成五视图概念图',
  'shape.hunyuan3d_2mv': '生成三维形状',
  'segment.p3sam': '识别模型部件',
  'segment.partfield': '智能部件分解',
  'abstract.plan': '规划低多边形结构',
  'abstract.build': '构建低多边形模型',
  'abstract.partfield_mc': '构建方块化模型',
  'connector.solve': '设计连接结构',
  'papercraft.cutplan': '生成裁切方案',
  'papercraft.unfold': '生成展开图',
  'manual.compile': '编写组装说明',
  'texture.hunyuan3d_paint': '生成表面纹理',
  'quality.review': '检查可制作性',
  'product.package': '整理最终文件',
  'architecture.house_analyze': '分析建筑结构',
  'papercraft.house_compile': '生成建筑纸模',
  'quality.house_review': '检查建筑纸模',
};

const RUN_STATUS_LABELS: Record<string, string> = {
  preparing: '准备中',
  running: '制作中',
  queued: '排队中',
  awaiting_agent: '等待规划',
  awaiting_approval: '等待批准',
  awaiting_human_review: '需要处理',
  completed: '已完成',
  succeeded: '已完成',
  failed: '制作失败',
  cancelled: '已停止',
  draft: '待开始',
  analyzing: '分析中',
  ready: '可以继续',
  'in-progress': '制作中',
  complete: '已完成',
};

const STAGE_LABELS: Record<string, string> = {
  provide_object: '理解制作目标',
  prepare_inputs: '整理输入素材',
  reconstruct_3d: '生成三维模型',
  inspect_3d: '检查三维模型',
  abstract_parts: '规划模型部件',
  design_connectors: '设计连接结构',
  test_fit: '检查装配效果',
  generate_cut_plan: '生成裁切方案',
  unfold: '生成展开图',
  texture: '生成表面效果',
  quality_review: '检查可制作性',
  package: '整理最终文件',
  print_assemble: '生成纸模文件',
};

export function toolLabel(tool: string): string {
  return TOOL_LABELS[tool] ?? tool.replaceAll(/[._-]+/g, ' ');
}

export function runStatusLabel(status?: string): string {
  return RUN_STATUS_LABELS[status ?? ''] ?? '状态更新中';
}

export function stageLabel(stage?: string): string {
  return STAGE_LABELS[stage ?? ''] ?? '正在制作';
}

export function mapStage(value?: string): WorkflowStage {
  return (
    STAGE_MAP[value ?? ''] ??
    (value?.includes('texture') ? 'texture' : value?.includes('quality') ? 'quality' : 'structure')
  );
}

export function mapJob(job: BffJob, index: number): AgentTask {
  const tool = job.tool_name ?? job.tool ?? `tool-${index + 1}`;
  const label = toolLabel(tool);
  const status =
    job.status === 'succeeded'
      ? 'complete'
      : job.status === 'failed' || job.status === 'cancelled'
        ? 'blocked'
        : job.status === 'running'
          ? 'working'
          : 'waiting';
  const progress =
    status === 'complete'
      ? 100
      : Math.max(
          0,
          Math.min(
            100,
            Math.round(
              Number(job.progress ?? (status === 'working' ? 1 : 0)) *
                (Number(job.progress ?? 0) <= 1 ? 100 : 1),
            ),
          ),
        );
  return {
    id: job.job_id,
    name: label,
    category: /manual|quality|plan|package/.test(tool) ? 'document' : 'making',
    stage: mapStage(tool),
    status,
    progress,
    currentTask:
      status === 'complete'
        ? '已完成，生成文件已登记'
        : status === 'blocked'
          ? errorText(job)
          : `${runStatusLabel(job.status)} · ${progress}%`,
    summary: `${label} · 独立制作任务`,
    logs: [
      {
        id: `${job.job_id}-status`,
        timestamp: job.completed_at ?? job.started_at ?? job.created_at ?? new Date().toISOString(),
        message: status === 'blocked' ? errorText(job) : `状态：${runStatusLabel(job.status)}`,
        level: status === 'blocked' ? 'error' : status === 'complete' ? 'success' : 'info',
      },
    ],
    animationState:
      status === 'working' ? (/quality/.test(tool) ? 'checking' : 'crafting') : 'idle',
    capabilities: [label, '可独立重试', '生成文件可追踪'],
  };
}

export function mapSession(
  run: BffRun,
  project: BffProject,
  jobs: readonly BffJob[] = [],
  events: readonly BffEvent[] = [],
): CreationSession {
  const terminal = run.status === 'completed';
  const blocked = run.status === 'failed' || run.status === 'cancelled';
  return {
    id: run.run_id,
    title: project.prompt || project.project_id,
    status: terminal
      ? 'complete'
      : run.status === 'failed'
        ? 'failed'
        : run.status === 'cancelled'
          ? 'cancelled'
          : run.status === 'preparing'
            ? 'analyzing'
            : run.status === 'awaiting_approval' || run.status === 'awaiting_human_review'
              ? 'ready'
              : 'in-progress',
    stage: mapStage(run.current_stage),
    referenceImage: null,
    messages: [
      {
        id: `${run.run_id}-status`,
        role: 'assistant',
        content: blocked
          ? `制作已停止：${runStatusLabel(run.status)}`
          : `${runStatusLabel(run.status)} · ${stageLabel(run.current_stage)}`,
        status: blocked ? 'error' : 'complete',
        createdAt: run.updated_at,
      },
    ],
    notes: [],
    proposals: [],
    selectedProposalId: null,
    finalProposalId: null,
    agentTasks: jobs.map(mapJob),
    suggestedPrompts: ['查看制作任务进度', '打开作品查看生成文件'],
    createdAt: run.created_at,
    updatedAt: run.updated_at,
    origin: 'user',
    backendRunId: run.run_id,
    backendProjectId: run.project_id,
    executionProfile: run.execution_profile,
    backendStatus: run.status,
    coordination: mapCoordination(run, events),
  };
}

function mapCoordination(
  run: BffRun,
  events: readonly BffEvent[],
): CoordinationSnapshot | undefined {
  if (!events.length) return undefined;
  const visible = events.filter((event) => {
    const title = event.payload?.title ?? '';
    return (
      event.agent_role === 'coordinator' ||
      title.includes('NemoHermes') ||
      title.includes('Agentic') ||
      title.includes('领域执行')
    );
  });
  if (!visible.length) return undefined;
  const latest = visible[visible.length - 1];
  const latestMetrics = [...visible]
    .reverse()
    .find((event) => Number.isFinite(Number(event.payload?.message_count)));
  const round = visible.filter(
    (event) => event.payload?.diagnostic_kind === 'turn_started',
  ).length;
  const noProgressSeconds = Number(latestMetrics?.payload?.no_progress_seconds ?? 0);
  const passedGate = [...(run.quality_gates ?? [])]
    .reverse()
    .find((gate) => gate.status === 'passed' && Number.isFinite(Number(gate.score)));
  const lastHandoffSequence = Math.max(
    0,
    ...visible
      .filter((event) => event.payload?.title === '领域执行已交给服务端 DAG')
      .map((event) => event.sequence),
  );
  const lastRepairSequence = Math.max(
    0,
    ...visible
      .filter((event) => event.payload?.title?.includes('修复轮次已启动'))
      .map((event) => event.sequence),
  );
  const repairActive = lastRepairSequence > lastHandoffSequence && run.status === 'running';
  const planningComplete = lastHandoffSequence > 0 && !repairActive;
  const failed = run.status === 'failed';
  const attention = run.status === 'awaiting_human_review' || noProgressSeconds >= 180;
  const state: CoordinationSnapshot['state'] = failed
    ? 'failed'
    : run.status === 'cancelled'
      ? 'waiting'
    : attention
      ? 'attention'
      : planningComplete
        ? 'complete'
        : run.status === 'cancelled'
          ? 'waiting'
          : 'working';
  const title = run.status === 'completed'
    ? '规划、执行与验收已完成'
    : run.status === 'awaiting_approval'
      ? '全部必需步骤已完成，等待批准'
      : failed
    ? '协调失败'
    : run.status === 'cancelled'
      ? '协调已停止'
      : repairActive && !planningComplete
        ? '正在生成安全修复方案'
        : planningComplete
          ? '规划已完成，执行 DAG 运行中'
          : noProgressSeconds >= 180
            ? '正在等待模型或工具返回'
            : `多 Agent 规划中${round > 0 ? ` · 第 ${round} 轮` : ''}`;
  const latestSummary =
    run.status === 'completed' || run.status === 'awaiting_approval'
      ? `全部必需 ToolJob 已完成，登记 ${run.artifacts?.length ?? 0} 个可追踪产物${passedGate ? `，质量门得分 ${Number(passedGate.score).toFixed(1)}` : ''}。`
      : friendlySummary(latest.payload?.summary ?? latest.payload?.title ?? '状态更新中');
  return {
    state,
    title,
    summary: latestSummary,
    updatedAt: latest.created_at || run.updated_at,
    round,
    messageCount: Number(latestMetrics?.payload?.message_count ?? 0),
    toolCallCount: Number(latestMetrics?.payload?.tool_call_count ?? 0),
    apiCallCount: Number(latestMetrics?.payload?.api_call_count ?? 0),
    noProgressSeconds,
    artifactCount: run.artifacts?.length ?? 0,
    qualityScore: passedGate ? Number(passedGate.score) : undefined,
    events: visible.slice(-8).map((event) => ({
      id: event.event_id,
      timestamp: event.created_at,
      title: event.payload?.title ?? event.event_type,
      summary: friendlySummary(event.payload?.summary ?? ''),
      tone:
        event.event_type === 'failure'
          ? 'error'
          : event.payload?.diagnostic_kind === 'stall_detected'
            ? 'warning'
            : event.event_type === 'handoff'
              ? 'success'
              : 'info',
    })),
  };
}

function friendlySummary(value: string): string {
  if (/Agentic 观察与修复轮次已启动/i.test(value)) {
    return '系统已保留成功产物，正在分析失败证据并生成安全重试方案。';
  }
  if (/PlanPatch 已通过可信编译器/i.test(value)) {
    return '自动修复方案已通过校验，正在重跑受影响步骤。';
  }
  if (/read operation timed out|view timed out/i.test(value)) {
    return '单张视图生成超时，系统正在保留其他已完成视图并自动重试。';
  }
  if (/upstream provider is temporarily unavailable/i.test(value)) {
    return '图像服务当前繁忙，系统会保留真实失败证据；请稍后重新运行。';
  }
  if (/no diagnostic output/i.test(value)) {
    return '协调进程结束，但没有返回可用诊断。';
  }
  const recovered = value.match(/Recovered (\d+) run-scoped Gateway task/i);
  if (recovered) {
    return `已从网关同步 ${recovered[1]} 个当前运行的工具任务证据。`;
  }
  if (/stop was acknowledged by external run/i.test(value)) {
    return '停止请求已被协调进程确认。';
  }
  if (/NemoHermes completed every mandatory product ToolJob/i.test(value)) {
    return '全部必需制作步骤已完成；服务端已依据持久化产物完成最终校验。';
  }
  return value;
}

function errorText(job: BffJob): string {
  const raw =
    typeof job.error === 'string' ? job.error : (job.error?.message ?? job.diagnostics?.join('；'));
  if (!raw) return `制作任务${runStatusLabel(job.status)}`;
  const exitCode = raw.match(/(?:DGX tool )?exited with code\s+(\d+)/i)?.[1];
  if (exitCode && /media\.prepare_(?:text_)?views/.test(job.tool_name ?? job.tool ?? '')) {
    return '参考视图未通过质量检查，系统将保留成功结果并自动修复；若重试耗尽会提示你处理。';
  }
  if (exitCode) return '当前制作步骤未通过校验，系统将尝试自动修复；若无法安全恢复会提示你处理。';
  if (/orphaned_agent_run/i.test(raw)) return '此前的规划进程已中断，请重新运行或停止。';
  if (/timeout|timed out/i.test(raw)) return '制作工具等待超时，请稍后重试。';
  if (/upstream provider is temporarily unavailable/i.test(raw)) {
    return '图像服务当前繁忙，请稍后重新运行。';
  }
  return raw;
}
