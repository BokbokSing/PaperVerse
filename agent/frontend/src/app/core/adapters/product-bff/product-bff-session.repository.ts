import { Injectable, inject } from '@angular/core';
import { CreationSession } from '../../models';
import { SessionRepository } from '../../ports';
import { ClockService } from '../../utilities/clock.service';
import { RuntimeIdService } from '../../utilities/runtime-id.service';
import { ProductBffClient } from './product-bff.client';
import { mapSession } from './product-bff.mapper';

@Injectable()
export class ProductBffSessionRepository implements SessionRepository {
  private readonly client = inject(ProductBffClient);
  private readonly clock = inject(ClockService);
  private readonly ids = inject(RuntimeIdService);

  async getDemoSessions(): Promise<readonly CreationSession[]> {
    const [runs, projects] = await Promise.all([this.client.listRuns(), this.client.listProjects()]);
    const byProject = new Map(projects.map((project) => [project.project_id, project]));
    return Promise.all(runs.map(async (run) => mapSession(run, byProject.get(run.project_id) ?? await this.client.getProject(run.project_id))));
  }

  async createBlankSession(): Promise<CreationSession> {
    const id = this.ids.next('session-untitled');
    const now = this.clock.nowIso();
    return { id, title: '未命名纸模', status: 'draft', stage: 'intent', referenceImage: null,
      messages: [{ id: `${id}-welcome`, role: 'assistant', content: '请输入制作目标。发送后将创建真实 DGX CUDA Run。', status: 'complete', createdAt: now }],
      notes: [], proposals: [], selectedProposalId: null, finalProposalId: null, agentTasks: [],
      suggestedPrompts: ['制作一个香蕉低多边形纸模', '制作一个苹果纸模'], createdAt: now, updatedAt: now, origin: 'user' };
  }
}
