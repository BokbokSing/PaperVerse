import { TestBed } from '@angular/core/testing';

import { ProductBffArtifactRepository } from './product-bff-artifact.repository';
import { ProductBffClient } from './product-bff.client';

describe('ProductBffArtifactRepository', () => {
  it('coalesces simultaneous artifact and gallery loads', async () => {
    const client = {
      listRuns: vi.fn().mockResolvedValue([
        {
          run_id: 'run_12345678',
          project_id: 'project_12345678',
          status: 'completed',
          current_stage: 'package',
          execution_profile: 'dgx_cuda',
          created_at: '2026-07-20T00:00:00Z',
          updated_at: '2026-07-20T01:00:00Z',
        },
      ]),
      getProject: vi.fn().mockResolvedValue({
        project_id: 'project_12345678',
        prompt: '纸模桃子',
        mode: 'text',
        created_at: '2026-07-20T00:00:00Z',
        updated_at: '2026-07-20T01:00:00Z',
      }),
      getManifest: vi.fn().mockResolvedValue({
        preferred_assets: {
          cover: 'layout_12345678',
          model: 'model_12345678',
          printable: 'print_12345678',
        },
        assets: [
          {
            asset_id: 'source_12345678',
            label: 'front.png',
            media_type: 'image/png',
            viewer: 'image',
            artifact_role: 'source',
            view_url: '/source.png',
          },
          {
            asset_id: 'cover_12345678',
            label: 'final_preview.png',
            media_type: 'image/png',
            viewer: 'image',
            artifact_role: 'final_preview',
            view_url: '/final.png',
          },
          {
            asset_id: 'layout_12345678',
            label: 'paper/pages/layout_page_1.svg',
            media_type: 'image/svg+xml',
            viewer: 'document',
            artifact_role: 'printable_preview',
            view_url: '/layout.svg',
          },
          {
            asset_id: 'model_12345678',
            label: 'model.glb',
            media_type: 'model/gltf-binary',
            viewer: 'model3d',
            artifact_role: 'textured_geometry',
            view_url: '/model/view',
            download_url: '/model/download',
          },
          {
            asset_id: 'print_12345678',
            label: 'printable_net.pdf',
            media_type: 'application/pdf',
            viewer: 'document',
            artifact_role: 'printable',
            view_url: '/print/view',
            download_url: '/print/download',
          },
        ],
      }),
    };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });
    const repository = TestBed.inject(ProductBffArtifactRepository);

    const [artifacts, displayItems] = await Promise.all([
      repository.listArtifacts(),
      repository.listDisplayItems(),
    ]);

    expect(artifacts).toHaveLength(1);
    expect(displayItems).toHaveLength(0);
    expect(artifacts[0]).toMatchObject({
      thumbnail: '/final.png',
      modelImage: '/final.png',
      modelUrl: '/model/view',
      modelDownload: '/model/download',
      blueprintDownload: '/print/download',
      blueprintImage: '/layout.svg',
      isInteractive: true,
    });
    expect(client.listRuns).toHaveBeenCalledTimes(1);
    expect(client.getProject).toHaveBeenCalledTimes(1);
    expect(client.getManifest).toHaveBeenCalledTimes(1);
  });

  it('caches an empty artifact result', async () => {
    const client = { listRuns: vi.fn().mockResolvedValue([]) };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });
    const repository = TestBed.inject(ProductBffArtifactRepository);

    await repository.listArtifacts();
    await repository.listDisplayItems();
    await repository.listArtifacts();

    expect(client.listRuns).toHaveBeenCalledTimes(1);
  });

  it('refreshes a previously cached artifact result on demand', async () => {
    const client = {
      listRuns: vi
        .fn()
        .mockResolvedValueOnce([])
        .mockResolvedValueOnce([
          {
            run_id: 'run_new_house',
            project_id: 'project_new_house',
            status: 'completed',
            current_stage: 'package',
            execution_profile: 'dgx_cuda',
            created_at: '2026-07-22T00:00:00Z',
            updated_at: '2026-07-22T01:00:00Z',
          },
        ]),
      getProject: vi.fn().mockResolvedValue({
        project_id: 'project_new_house',
        prompt: 'A 字形建筑纸模',
        mode: 'text',
        created_at: '2026-07-22T00:00:00Z',
        updated_at: '2026-07-22T01:00:00Z',
      }),
      getManifest: vi.fn().mockResolvedValue({
        preferred_assets: { printable: 'print_new_house' },
        assets: [
          {
            asset_id: 'print_new_house',
            label: 'print_sheet_01.png',
            media_type: 'image/png',
            viewer: 'image',
            artifact_role: 'printable',
            view_url: '/house.png',
          },
        ],
      }),
    };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });
    const repository = TestBed.inject(ProductBffArtifactRepository);

    expect(await repository.listArtifacts()).toEqual([]);
    expect(await repository.listArtifacts()).toEqual([]);
    expect(await repository.refreshArtifacts()).toHaveLength(1);
    expect(client.listRuns).toHaveBeenCalledTimes(2);
  });

  it('matches the creation record order by putting the newest run first', async () => {
    const runs = [
      {
        run_id: 'run_older_house',
        project_id: 'project_older_house',
        status: 'completed',
        current_stage: 'package',
        execution_profile: 'dgx_cuda',
        created_at: '2026-07-21T10:00:00Z',
        updated_at: '2026-07-22T09:00:00Z',
      },
      {
        run_id: 'run_newer_house',
        project_id: 'project_newer_house',
        status: 'completed',
        current_stage: 'package',
        execution_profile: 'dgx_cuda',
        created_at: '2026-07-21T17:00:00Z',
        updated_at: '2026-07-22T08:00:00Z',
      },
    ];
    const client = {
      listRuns: vi.fn().mockResolvedValue(runs),
      getProject: vi.fn().mockImplementation((projectId: string) =>
        Promise.resolve({
          project_id: projectId,
          prompt: projectId,
          mode: 'text',
          created_at: '2026-07-21T00:00:00Z',
          updated_at: '2026-07-21T00:00:00Z',
        }),
      ),
      getManifest: vi.fn().mockImplementation((runId: string) =>
        Promise.resolve({
          assets: [
            {
              asset_id: `${runId}_print`,
              label: 'printable_net.pdf',
              media_type: 'application/pdf',
              viewer: 'document',
              artifact_role: 'printable',
              view_url: `/${runId}.pdf`,
            },
          ],
        }),
      ),
    };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });

    const artifacts = await TestBed.inject(ProductBffArtifactRepository).listArtifacts();

    expect(artifacts.map((artifact) => artifact.id)).toEqual([
      'run_newer_house',
      'run_older_house',
    ]);
    expect(artifacts[0].galleryPlacement).toMatchObject({ x: 8, y: 8 });
  });

  it('excludes terminal runs that have no final product deliverable', async () => {
    const client = {
      listRuns: vi.fn().mockResolvedValue([
        {
          run_id: 'run_partial1234',
          project_id: 'project_partial1234',
          status: 'awaiting_human_review',
          current_stage: 'capture',
          execution_profile: 'dgx_cuda',
          created_at: '2026-07-20T00:00:00Z',
          updated_at: '2026-07-20T01:00:00Z',
        },
      ]),
      getProject: vi.fn().mockResolvedValue({
        project_id: 'project_partial1234',
        prompt: '未完成输入',
        mode: 'text',
        created_at: '2026-07-20T00:00:00Z',
        updated_at: '2026-07-20T01:00:00Z',
      }),
      getManifest: vi.fn().mockResolvedValue({
        assets: [
          {
            asset_id: 'source_partial1234',
            label: 'front.png',
            media_type: 'image/png',
            viewer: 'image',
            artifact_role: 'source',
            view_url: '/front.png',
          },
        ],
      }),
    };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });

    expect(await TestBed.inject(ProductBffArtifactRepository).listArtifacts()).toEqual([]);
  });

  it('limits manifest request concurrency while preserving activity order', async () => {
    const runs = Array.from({ length: 9 }, (_, index) => ({
      run_id: `run_${index}`,
      project_id: `project_${index}`,
      status: 'completed',
      current_stage: 'package',
      execution_profile: 'dgx_cuda',
      created_at: `2026-07-21T${String(index).padStart(2, '0')}:00:00Z`,
      updated_at: `2026-07-22T${String(index).padStart(2, '0')}:00:00Z`,
    }));
    let activeRequests = 0;
    let maximumActiveRequests = 0;
    const client = {
      listRuns: vi.fn().mockResolvedValue(runs),
      getProject: vi.fn().mockImplementation((projectId: string) =>
        Promise.resolve({
          project_id: projectId,
          prompt: projectId,
          mode: 'text',
          created_at: '2026-07-21T00:00:00Z',
          updated_at: '2026-07-22T00:00:00Z',
        }),
      ),
      getManifest: vi.fn().mockImplementation(async (runId: string) => {
        activeRequests += 1;
        maximumActiveRequests = Math.max(maximumActiveRequests, activeRequests);
        await new Promise((resolve) => setTimeout(resolve, 5));
        activeRequests -= 1;
        return {
          assets: [
            {
              asset_id: `${runId}_print`,
              label: 'printable_net.pdf',
              media_type: 'application/pdf',
              viewer: 'document',
              artifact_role: 'printable',
              view_url: `/${runId}.pdf`,
            },
          ],
        };
      }),
    };
    TestBed.configureTestingModule({
      providers: [ProductBffArtifactRepository, { provide: ProductBffClient, useValue: client }],
    });

    const artifacts = await TestBed.inject(ProductBffArtifactRepository).listArtifacts();

    expect(maximumActiveRequests).toBeLessThanOrEqual(4);
    expect(artifacts.map((artifact) => artifact.id)).toEqual(
      runs.map((run) => run.run_id).reverse(),
    );
  });
});
