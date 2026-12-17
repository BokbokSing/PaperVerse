import { BffEvent, BffJob, BffProject, BffRun } from './product-bff.client';
import { mapJob, mapSession, runStatusLabel, toolLabel } from './product-bff.mapper';

describe('Product BFF presentation mapping', () => {
  it('presents internal tool and run states as user-facing Chinese', () => {
    expect(toolLabel('media.prepare_text_views')).toBe('生成多视图参考');
    expect(runStatusLabel('awaiting_human_review')).toBe('需要处理');

    const job = mapJob(
      {
        job_id: 'job_1',
        tool_name: 'product.package',
        status: 'failed',
        error: 'DGX tool exited with code 2',
      } satisfies BffJob,
      0,
    );

    expect(job.name).toBe('整理最终文件');
    expect(job.currentTask).toBe('当前制作步骤未通过校验，系统将尝试自动修复；若无法安全恢复会提示你处理。');
    expect(job.summary).not.toContain('ToolJob');
    expect(job.capabilities.join(' ')).not.toContain('ArtifactRef');
  });

  it('explains multiview quality repair without exposing process exit codes', () => {
    const job = mapJob({
      job_id: 'job_views', tool_name: 'media.prepare_text_views', status: 'failed',
      error: 'DGX tool exited with code 2',
    } satisfies BffJob, 0);
    expect(job.currentTask).toContain('参考视图未通过质量检查');
    expect(job.currentTask).toContain('自动修复');
    expect(job.currentTask).not.toContain('错误码');
  });

  it('describes a run without exposing orchestration implementation details', () => {
    const run = {
      run_id: 'run_12345678',
      project_id: 'project_12345678',
      status: 'awaiting_approval',
      current_stage: 'package',
      execution_profile: 'dgx_cuda',
      created_at: '2026-07-21T00:00:00Z',
      updated_at: '2026-07-21T01:00:00Z',
    } satisfies BffRun;
    const project = {
      project_id: run.project_id,
      prompt: '制作一个桃子',
      mode: 'text',
      created_at: run.created_at,
      updated_at: run.updated_at,
    } satisfies BffProject;

    const session = mapSession(run, project);

    expect(session.messages[0]?.content).toBe('等待批准 · 整理最终文件');
    expect(session.messages[0]?.content).not.toMatch(/Product BFF|DAG|ToolJob|ArtifactRef/);
  });

  it('projects coordination evidence separately from gateway jobs', () => {
    const run = {
      run_id: 'run_1', project_id: 'project_1', status: 'running',
      current_stage: 'provide_object', execution_profile: 'dgx_cuda',
      created_at: '2026-07-21T00:00:00Z', updated_at: '2026-07-21T00:01:00Z',
    } satisfies BffRun;
    const project = {
      project_id: 'project_1', prompt: '制作梨', mode: 'text',
      created_at: run.created_at, updated_at: run.updated_at,
    } satisfies BffProject;
    const events = [
      {
        event_id: 'event_1', sequence: 1, created_at: run.updated_at,
        event_type: 'diagnostic', agent_role: 'coordinator',
        payload: { title: 'Hermes 运行心跳', message_count: 3, tool_call_count: 1 },
      },
      {
        event_id: 'event_2', sequence: 2, created_at: run.updated_at,
        event_type: 'handoff', agent_role: 'coordinator',
        payload: { title: '领域执行已交给服务端 DAG', summary: 'Recovered 1 run-scoped Gateway task(s).' },
      },
    ] satisfies readonly BffEvent[];

    const session = mapSession(run, project, [], events);

    expect(session.agentTasks).toHaveLength(0);
    expect(session.coordination?.title).toBe('规划已完成，执行 DAG 运行中');
    expect(session.coordination?.messageCount).toBe(3);
    expect(session.coordination?.summary).toContain('已从网关同步 1 个');
    expect(session.coordination?.artifactCount).toBe(0);
  });
});
