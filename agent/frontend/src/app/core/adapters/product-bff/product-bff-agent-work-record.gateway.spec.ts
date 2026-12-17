import { TestBed } from '@angular/core/testing';
import { describe, expect, it } from 'vitest';
import { ProductBffAgentWorkRecordGateway } from './product-bff-agent-work-record.gateway';
import { ProductBffClient } from './product-bff.client';

describe('ProductBffAgentWorkRecordGateway', () => {
  it('uses the Tool Gateway finished_at timestamp for completed-job duration', async () => {
    TestBed.configureTestingModule({
      providers: [
        ProductBffAgentWorkRecordGateway,
        {
          provide: ProductBffClient,
          useValue: {
            getJobs: async () => [
              {
                job_id: 'tooljob-1',
                tool: 'system.preflight',
                status: 'succeeded',
                started_at: '2026-07-21T11:00:05.000Z',
                finished_at: '2026-07-21T11:00:05.674Z',
                artifacts: [],
              },
            ],
          },
        },
      ],
    });

    const record = await TestBed.inject(ProductBffAgentWorkRecordGateway).getRecord(
      'run-1',
      'tooljob-1',
    );

    expect(record?.entries[0].completedAt).toBe('2026-07-21T11:00:05.674Z');
    expect(record?.entries[0].durationMs).toBe(674);
  });
});
