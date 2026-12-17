import { Injectable } from '@angular/core';
import type { ManufacturingRoute } from '../../models';

export interface BffProject {
  project_id: string;
  prompt: string;
  mode: string;
  manufacturing_route?: ManufacturingRoute;
  include_cross_view_cartoon?: boolean;
  created_at: string;
  updated_at: string;
}

export interface BffRun {
  run_id: string;
  project_id: string;
  status: string;
  current_stage: string;
  execution_profile: 'mac_local' | 'dgx_cuda';
  created_at: string;
  updated_at: string;
  artifacts?: readonly unknown[];
  quality_gates?: readonly { status?: string; score?: number; stage?: string }[];
}

export interface BffJob {
  job_id: string;
  tool_name?: string;
  tool?: string;
  status: string;
  progress?: number;
  artifact_count?: number;
  created_at?: string;
  started_at?: string;
  completed_at?: string;
  finished_at?: string;
  diagnostics?: string[];
  error?: { message?: string } | string | null;
  artifacts?: { artifact_id: string; label?: string; name?: string; media_type?: string }[];
}

export interface BffEvent {
  event_id: string;
  sequence: number;
  created_at: string;
  event_type: string;
  agent_role: string;
  stage?: string;
  payload?: {
    title?: string;
    summary?: string;
    diagnostic_kind?: string;
    message_count?: number;
    tool_call_count?: number;
    api_call_count?: number;
    no_progress_seconds?: number;
    status?: string;
    tool?: string;
  };
}

export interface BffAsset {
  asset_id: string;
  kind?: string;
  label: string;
  media_type: string;
  viewer: string;
  view_url?: string;
  download_url?: string;
  stage?: string;
  artifact_role?: string;
  size_bytes?: number;
  preview_mode?: string;
  review_relevant?: boolean;
}

export interface BffViewerManifest {
  assets: BffAsset[];
  preferred_assets?: Partial<Record<'cover' | 'model' | 'printable' | 'bundle', string>>;
}

export interface BffRunChatResponse {
  schema_version: '1.0';
  run_id: string;
  intent:
    | 'progress'
    | 'explain_failure'
    | 'retry_guidance'
    | 'parameter_guidance'
    | 'open_artifacts'
    | 'general';
  reply: string;
  ui_action: 'none' | 'open_progress' | 'open_artifacts';
  read_only: true;
}

@Injectable({ providedIn: 'root' })
export class ProductBffClient {
  async listRuns(): Promise<readonly BffRun[]> {
    return (await this.json<{ runs: BffRun[] }>('/api/v2/runs?view=summary')).runs ?? [];
  }

  async listProjects(): Promise<readonly BffProject[]> {
    return (await this.json<{ projects: BffProject[] }>('/api/v2/projects')).projects ?? [];
  }

  getRun(runId: string): Promise<BffRun> {
    return this.json(`/api/v2/runs/${encodeURIComponent(runId)}`);
  }

  getProject(projectId: string): Promise<BffProject> {
    return this.json(`/api/v2/projects/${encodeURIComponent(projectId)}`);
  }

  async getJobs(runId: string): Promise<readonly BffJob[]> {
    return (
      (
        await this.json<{ jobs: BffJob[] }>(
          `/api/v2/runs/${encodeURIComponent(runId)}/gateway-jobs`,
          { signal: AbortSignal.timeout(2500) },
        )
      ).jobs ?? []
    );
  }

  async getEvents(runId: string): Promise<readonly BffEvent[]> {
    return (
      (
        await this.json<{ events: BffEvent[] }>(
          `/api/v2/runs/${encodeURIComponent(runId)}/events?after=0`,
        )
      ).events ?? []
    );
  }

  async getManifest(runId: string): Promise<BffViewerManifest> {
    return this.json(`/api/v2/runs/${encodeURIComponent(runId)}/viewer-manifest`, {
      signal: AbortSignal.timeout(10_000),
    });
  }

  async createRun(
    prompt: string,
    executionProfile: 'mac_local' | 'dgx_cuda' = 'dgx_cuda',
    file?: File,
    manufacturingRoute: ManufacturingRoute = 'template',
    includeCrossViewCartoon = false,
  ): Promise<{ project: BffProject; run: BffRun }> {
    const projectRequest: RequestInit = file
      ? (() => {
          const form = new FormData();
          form.set('mode', 'images');
          form.set('prompt', prompt);
          form.set('manufacturing_route', manufacturingRoute);
          form.set('include_cross_view_cartoon', String(includeCrossViewCartoon));
          form.set('file', file, file.name);
          return { method: 'POST', body: form };
        })()
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode: 'text',
            prompt,
            manufacturing_route: manufacturingRoute,
            include_cross_view_cartoon: includeCrossViewCartoon,
          }),
        };
    const project = await this.json<BffProject>('/api/v2/projects', projectRequest);
    const run = await this.json<BffRun>(
      `/api/v2/projects/${encodeURIComponent(project.project_id)}/runs`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ execution_profile: executionProfile }),
      },
    );
    return { project, run };
  }

  async decide(runId: string, action: 'approve' | 'rerun' | 'stop'): Promise<BffRun> {
    const note =
      action === 'rerun'
        ? '用户从制作工坊明确请求重试失败节点；保留当前制作目标、执行配置与安全约束。'
        : undefined;
    return this.json(`/api/v2/runs/${encodeURIComponent(runId)}/decisions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, ...(note ? { note } : {}) }),
    });
  }

  chatRun(runId: string, message: string): Promise<BffRunChatResponse> {
    return this.json(`/api/v2/runs/${encodeURIComponent(runId)}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
      signal: AbortSignal.timeout(150_000),
    });
  }

  private async json<T>(url: string, init?: RequestInit): Promise<T> {
    const response = await fetch(url, init);
    if (!response.ok) {
      const payload = (await response.json().catch(() => null)) as {
        error?: { message?: string };
      } | null;
      throw new Error(payload?.error?.message ?? `${response.status} ${response.statusText}`);
    }
    return response.json() as Promise<T>;
  }
}
