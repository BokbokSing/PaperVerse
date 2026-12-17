import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { ChatRequest, ChatStreamEvent } from '../../models';
import { ChatGateway } from '../../ports';
import { ProductBffClient } from './product-bff.client';
import { mapSession } from './product-bff.mapper';

@Injectable()
export class ProductBffChatGateway implements ChatGateway {
  private readonly client = inject(ProductBffClient);

  send(request: ChatRequest): Observable<ChatStreamEvent> {
    return new Observable((subscriber) => {
      let cancelled = false;
      if (request.runId) {
        subscriber.next({
          type: 'thinking',
          label: 'Hermes 正在查看当前任务；制作流程会继续运行',
        });
        void this.client
          .chatRun(request.runId, request.text)
          .then((response) => {
            if (cancelled) return;
            subscriber.next({ type: 'completed', message: response.reply });
            if (response.ui_action === 'open_progress') {
              subscriber.next({ type: 'navigation', target: 'progress' });
            } else if (response.ui_action === 'open_artifacts') {
              subscriber.next({ type: 'navigation', target: 'artifacts' });
            }
            subscriber.complete();
          })
          .catch((error) => {
            if (!cancelled) {
              subscriber.next({
                type: 'error',
                message: error instanceof Error ? error.message : 'Hermes 暂时无法回答当前任务',
              });
              subscriber.complete();
            }
          });
        return () => {
          cancelled = true;
        };
      }
      subscriber.next({ type: 'thinking', label: '正在创建项目并启动 DGX CUDA 制作任务' });
      void this.client
        .createRun(
          request.text,
          'dgx_cuda',
          request.file,
          request.manufacturingRoute,
          request.includeCrossViewCartoon,
        )
        .then(async ({ project, run }) => {
          if (cancelled) return;
          subscriber.next({
            type: 'completed',
            message: `制作任务已创建（编号：${run.run_id}）。系统会按计划逐步生成模型、展开图和最终文件。`,
          });
          const [current, jobs, events] = await Promise.all([
            this.client.getRun(run.run_id).catch(() => run),
            this.client.getJobs(run.run_id).catch(() => []),
            this.client.getEvents(run.run_id).catch(() => []),
          ]);
          if (cancelled) return;
          subscriber.next({
            type: 'session-update',
            session: mapSession(current, project, jobs, events),
          });
          subscriber.complete();
        })
        .catch((error) => {
          if (!cancelled) {
            subscriber.next({
              type: 'error',
              message: error instanceof Error ? error.message : '无法创建真实运行',
            });
            subscriber.complete();
          }
        });
      return () => {
        cancelled = true;
      };
    });
  }
}
