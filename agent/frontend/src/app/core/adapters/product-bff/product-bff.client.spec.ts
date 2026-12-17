import { TestBed } from '@angular/core/testing';
import { ProductBffClient } from './product-bff.client';

describe('ProductBffClient', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('uploads a selected reference image as multipart before starting a DGX Run', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({
        project_id: 'project_image1234', prompt: '香蕉', mode: 'images',
        created_at: '2026-07-20T00:00:00Z', updated_at: '2026-07-20T00:00:00Z',
      }), { status: 201, headers: { 'Content-Type': 'application/json' } }))
      .mockResolvedValueOnce(new Response(JSON.stringify({
        run_id: 'run_image1234', project_id: 'project_image1234', status: 'preparing',
        current_stage: 'provide_object', execution_profile: 'dgx_cuda',
        created_at: '2026-07-20T00:00:00Z', updated_at: '2026-07-20T00:00:00Z',
      }), { status: 202, headers: { 'Content-Type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    const client = TestBed.inject(ProductBffClient);
    const file = new File(['image-bytes'], 'banana.png', { type: 'image/png' });

    const result = await client.createRun('香蕉', 'dgx_cuda', file, 'vsa_layer_a', true);

    const body = fetchMock.mock.calls[0][1]?.body as FormData;
    expect(body).toBeInstanceOf(FormData);
    expect(body.get('mode')).toBe('images');
    expect(body.get('prompt')).toBe('香蕉');
    expect(body.get('manufacturing_route')).toBe('vsa_layer_a');
    expect(body.get('include_cross_view_cartoon')).toBe('true');
    expect((body.get('file') as File).name).toBe('banana.png');
    expect(fetchMock.mock.calls[1][0]).toContain('/api/v2/projects/project_image1234/runs');
    expect(fetchMock.mock.calls[1][1]?.body).toContain('dgx_cuda');
    expect(result.run.run_id).toBe('run_image1234');
  });

  it('binds a read-only Hermes conversation to the current Run', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          schema_version: '1.0',
          run_id: 'run_chat1234',
          intent: 'progress',
          reply: '当前正在生成模型。',
          ui_action: 'open_progress',
          read_only: true,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const client = TestBed.inject(ProductBffClient);

    const response = await client.chatRun('run_chat1234', '现在做到哪里了？');

    expect(fetchMock.mock.calls[0][0]).toBe('/api/v2/runs/run_chat1234/chat');
    expect(fetchMock.mock.calls[0][1]?.body).toBe(JSON.stringify({ message: '现在做到哪里了？' }));
    expect(response.ui_action).toBe('open_progress');
    expect(response.read_only).toBe(true);
  });
});
