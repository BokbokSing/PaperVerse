import { Injectable, inject } from '@angular/core';
import { Artifact, GalleryDisplayItem } from '../../models';
import { ArtifactRepository } from '../../ports';
import { BffAsset, BffViewerManifest, ProductBffClient } from './product-bff.client';
import { runStatusLabel } from './product-bff.mapper';

const FALLBACK = '/assets/images/gallery/artifact-placeholder.svg';

@Injectable()
export class ProductBffArtifactRepository implements ArtifactRepository {
  private readonly client = inject(ProductBffClient);
  private cache: Artifact[] = [];
  private loaded = false;
  private inFlight: Promise<readonly Artifact[]> | null = null;

  async listArtifacts(): Promise<readonly Artifact[]> {
    if (this.loaded) return this.cache;
    return this.startLoad();
  }

  async refreshArtifacts(): Promise<readonly Artifact[]> {
    this.loaded = false;
    return this.startLoad();
  }

  private async startLoad(): Promise<readonly Artifact[]> {
    if (this.inFlight) return this.inFlight;
    this.inFlight = this.loadArtifacts();
    try {
      return await this.inFlight;
    } finally {
      this.inFlight = null;
    }
  }

  async getArtifact(id: string): Promise<Artifact | null> {
    if (!this.loaded) await this.listArtifacts();
    return this.cache.find((item) => item.id === id) ?? null;
  }
  async listDisplayItems(): Promise<readonly GalleryDisplayItem[]> {
    return [];
  }

  private async loadArtifacts(): Promise<readonly Artifact[]> {
    const runs = await this.client.listRuns();
    const orderedRuns = runs
      .filter((run) =>
        ['completed', 'awaiting_approval', 'awaiting_human_review'].includes(run.status),
      )
      .slice()
      .sort(
        (left, right) =>
          Date.parse(right.created_at) - Date.parse(left.created_at) ||
          right.run_id.localeCompare(left.run_id),
      );
    const results = await mapWithConcurrency(
      orderedRuns,
      4,
      async (run, index) => {
        try {
          const project = await this.client.getProject(run.project_id);
          const manifest = await this.client
            .getManifest(run.run_id)
            .catch((): BffViewerManifest => ({ assets: [] }));
          const assets = manifest.assets ?? [];
          const byId = new Map(assets.map((asset) => [asset.asset_id, asset]));
          const preferred = manifest.preferred_assets ?? {};
          const model = assetFor(preferred.model, byId) ?? bestModel(assets);
          const printable = assetFor(preferred.printable, byId) ?? bestPrintable(assets);
          const bundle = assetFor(preferred.bundle, byId) ?? bestBundle(assets);
          if (!model && !printable && !bundle) return null;

          const cover =
            bestModelCover(assets) ??
            assetFor(preferred.cover, byId) ??
            bestCover(assets);
          const blueprintPreview = bestBlueprintPreview(assets) ?? cover;
          const preview = cover?.view_url ?? FALLBACK;
          return {
            id: run.run_id,
            title: project.prompt || run.run_id,
            titleEn: run.run_id,
            status: 'complete' as const,
            thumbnail: preview,
            modelImage: preview,
            modelUrl: model?.view_url,
            blueprintImage: blueprintPreview?.view_url ?? preview,
            modelDownload:
              model?.download_url ??
              model?.view_url ??
              bundle?.download_url ??
              bundle?.view_url ??
              '#',
            blueprintDownload:
              printable?.download_url ??
              printable?.view_url ??
              bundle?.download_url ??
              bundle?.view_url ??
              '#',
            difficulty: 3,
            estimatedMinutes: 120,
            completedAt: run.updated_at,
            description: `制作状态：${runStatusLabel(run.status)}`,
            summary: `${[model, printable, bundle].filter(Boolean).length} 类最终文件 · 共 ${assets.length} 个可追踪文件`,
            materials: [{ label: '执行配置', value: run.execution_profile }],
            manufacturability: 100,
            manufacturabilityLabel: '以质量门结果为准',
            partMap: {
              defaultPartId: 'whole',
              parts: [
                {
                  id: 'whole',
                  label: '完整模型',
                  modelHotspot: { x: 50, y: 50 },
                  blueprintHotspot: { x: 50, y: 50 },
                  highlightColor: '#ff8a65',
                },
              ],
            },
            galleryPlacement: {
              x: 8 + (index % 4) * 23,
              y: 8 + Math.floor(index / 4) * 25,
              width: 20,
              rotation: 0,
              layer: index,
            },
            isInteractive: Boolean(model || printable || bundle),
            isUnread: false,
          } satisfies Artifact;
        } catch {
          return null;
        }
      },
    );
    this.cache = results
      .flatMap((artifact) => (artifact ? [artifact] : []))
      .map((artifact, index) => ({
        ...artifact,
        galleryPlacement: {
          x: 8 + (index % 4) * 23,
          y: 8 + Math.floor(index / 4) * 25,
          width: 20,
          rotation: 0,
          layer: index,
        },
      }));
    this.loaded = true;
    return this.cache;
  }
}

async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;
  const runners = Array.from(
    { length: Math.min(Math.max(1, concurrency), items.length) },
    async () => {
      while (nextIndex < items.length) {
        const index = nextIndex++;
        results[index] = await worker(items[index], index);
      }
    },
  );
  await Promise.all(runners);
  return results;
}

function assetFor(
  id: string | undefined,
  assets: ReadonlyMap<string, BffAsset>,
): BffAsset | undefined {
  return id ? assets.get(id) : undefined;
}

function bestModel(assets: readonly BffAsset[]): BffAsset | undefined {
  return bestAsset(
    assets.filter((asset) => asset.viewer === 'model3d'),
    [
      ['textured_abstract_mesh', 2000],
      ['abstract_geometry', 1000],
      ['textured_geometry', 700],
      ['geometry', 700],
      ['base_geometry', 600],
      ['segmented_geometry', 300],
      ['abstract_mesh', 300],
      ['textured', 100],
      ['house_proxy', 200],
    ],
  );
}

function bestPrintable(assets: readonly BffAsset[]): BffAsset | undefined {
  return bestAsset(
    assets.filter((asset) => asset.viewer === 'document'),
    [
      ['printable', 1000],
      ['printable_net', 500],
      ['layout.pdf', 400],
      ['layout.svg', 350],
      ['assembly_manual', 100],
    ],
  );
}

function bestBundle(assets: readonly BffAsset[]): BffAsset | undefined {
  return assets.find(
    (asset) => asset.artifact_role === 'product_bundle' || asset.label.endsWith('.zip'),
  );
}

function bestCover(assets: readonly BffAsset[]): BffAsset | undefined {
  return bestAsset(
    assets.filter(
      (asset) =>
        asset.viewer === 'image' ||
        (asset.viewer === 'document' && asset.label.toLocaleLowerCase('en-US').endsWith('.svg')),
    ),
    [
      ['printable_preview', 3000],
      ['work/bundle/house/refined/print_sheet', 2000],
      ['work/upstream/house/refined/print_sheet', 1900],
      ['print_sheet', 1500],
      ['layout_page', 1400],
      ['/layout.svg', 1300],
      ['numbered_parts', 1200],
      ['final_preview', 900],
      ['unified_overview_contact_sheet', 800],
      ['simulation_comparison_contact_sheet', 700],
      ['simulated_reassembly_contact_sheet', 650],
      ['canonical_model_front_audit_clean', 600],
      ['canonical_model_front', 550],
      ['view_pose_contact_sheet', 200],
      ['texture_map', 100],
      ['texture_atlas', 100],
      ['source', -1000],
      ['mask', -800],
    ],
  );
}

function bestModelCover(assets: readonly BffAsset[]): BffAsset | undefined {
  const weights = [
    ['human_review/views/output/front_right', 4000],
    ['human_review/views/output/front_left', 3900],
    ['human_review/views/output/front.png', 3800],
    ['canonical_model_front_audit_clean', 3700],
    ['canonical_model_front', 3600],
    ['final_model_preview', 3500],
    ['final_preview', 3400],
    ['simulated_reassembly_contact_sheet', 2500],
  ] as const;
  return bestAsset(
    assets.filter((asset) => {
      if (asset.viewer !== 'image') return false;
      const text = `${asset.artifact_role ?? ''} ${asset.label}`.toLocaleLowerCase('en-US');
      return weights.some(([token]) => text.includes(token));
    }),
    weights,
  );
}

function bestBlueprintPreview(assets: readonly BffAsset[]): BffAsset | undefined {
  return bestAsset(
    assets.filter(
      (asset) =>
        asset.viewer === 'image' ||
        (asset.viewer === 'document' && asset.label.toLocaleLowerCase('en-US').endsWith('.svg')),
    ),
    [
      ['printable_preview', 2000],
      ['work/bundle/house/refined/print_sheet', 1600],
      ['work/upstream/house/refined/print_sheet', 1500],
      ['print_sheet', 1200],
      ['layout_page', 1100],
      ['/layout.svg', 1000],
      ['numbered_parts', 900],
      ['unified_overview_contact_sheet', 400],
      ['source', -1000],
      ['mask', -800],
    ],
  );
}

function bestAsset(
  assets: readonly BffAsset[],
  weights: readonly (readonly [token: string, score: number])[],
): BffAsset | undefined {
  return assets.reduce<{ asset: BffAsset; score: number } | undefined>((best, asset) => {
    const text = `${asset.artifact_role ?? ''} ${asset.label}`.toLocaleLowerCase('en-US');
    const score = weights.reduce(
      (total, [token, points]) => total + (text.includes(token) ? points : 0),
      0,
    );
    return !best || score > best.score ? { asset, score } : best;
  }, undefined)?.asset;
}
