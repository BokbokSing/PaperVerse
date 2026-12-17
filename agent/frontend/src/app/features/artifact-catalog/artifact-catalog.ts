import { ChangeDetectionStrategy, Component, computed, effect, inject, input, output, signal } from '@angular/core';
import { DomSanitizer, SafeResourceUrl } from '@angular/platform-browser';
import { NgIcon } from '@ng-icons/core';
import { lucideDownload, lucideExternalLink, lucideFileText, lucideRefreshCw, lucideX } from '@ng-icons/lucide';

import { BffAsset, ProductBffClient } from '../../core/adapters/product-bff/product-bff.client';
import { GlbPreviewComponent } from '../artifact-viewer/glb-preview/glb-preview';

type ArtifactCategory = 'all' | 'final' | 'model' | 'printable' | 'texture' | 'image' | 'report' | 'package' | 'other';

interface CatalogAsset extends BffAsset {
  readonly category: Exclude<ArtifactCategory, 'all'>;
  readonly preferred: boolean;
}

const CATEGORY_LABELS: Record<ArtifactCategory, string> = {
  all: '全部', final: '最终交付', model: '3D 模型', printable: '展开与图纸', texture: '纹理',
  image: '图像证据', report: '报告与数据', package: '打包文件', other: '其他文件',
};

const STAGE_LABELS: Record<string, string> = {
  provide_object: '输入准备', confirm_subject: '主体确认', inspect_3d: '3D 重建与纹理',
  design_papercraft: '纸模设计', print_assemble: '检查与交付',
};

@Component({
  selector: 'pv-artifact-catalog',
  imports: [GlbPreviewComponent, NgIcon],
  templateUrl: './artifact-catalog.html',
  styleUrl: './artifact-catalog.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ArtifactCatalogComponent {
  readonly runId = input.required<string>();
  readonly projectTitle = input('当前项目');
  readonly closeRequested = output<void>();

  protected readonly closeIcon = lucideX;
  protected readonly downloadIcon = lucideDownload;
  protected readonly externalIcon = lucideExternalLink;
  protected readonly reportIcon = lucideFileText;
  protected readonly refreshIcon = lucideRefreshCw;
  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly assets = signal<readonly CatalogAsset[]>([]);
  protected readonly selectedId = signal<string | null>(null);
  protected readonly query = signal('');
  protected readonly category = signal<ArtifactCategory>('all');
  protected readonly stage = signal('all');
  protected readonly textPreview = signal<string | null>(null);
  protected readonly textPreviewLoading = signal(false);
  protected readonly selected = computed(() =>
    this.assets().find((asset) => asset.asset_id === this.selectedId()) ?? null,
  );
  protected readonly stages = computed(() =>
    [...new Set(this.assets().map((asset) => asset.stage).filter((value): value is string => Boolean(value)))],
  );
  protected readonly categories = computed(() =>
    (Object.keys(CATEGORY_LABELS) as ArtifactCategory[]).map((value) => ({
      value,
      label: CATEGORY_LABELS[value],
      count: value === 'all' ? this.assets().length : this.assets().filter((asset) => asset.category === value).length,
    })).filter((item) => item.value === 'all' || item.count > 0),
  );
  protected readonly filteredAssets = computed(() => {
    const query = this.query().trim().toLowerCase();
    return this.assets().filter((asset) =>
      (this.category() === 'all' || asset.category === this.category()) &&
      (this.stage() === 'all' || asset.stage === this.stage()) &&
      (!query || `${asset.label} ${asset.artifact_role ?? ''} ${asset.media_type}`.toLowerCase().includes(query)),
    );
  });
  protected readonly selectedSafeUrl = computed<SafeResourceUrl | null>(() => {
    const url = this.selected()?.view_url;
    return url ? this.sanitizer.bypassSecurityTrustResourceUrl(url) : null;
  });

  private readonly client = inject(ProductBffClient);
  private readonly sanitizer = inject(DomSanitizer);
  private requestVersion = 0;

  constructor() {
    effect(() => void this.load(this.runId()));
  }

  protected retry(): void { void this.load(this.runId()); }
  protected setQuery(event: Event): void { this.query.set((event.target as HTMLInputElement).value); }
  protected setCategory(event: Event): void { this.category.set((event.target as HTMLSelectElement).value as ArtifactCategory); }
  protected setStage(event: Event): void { this.stage.set((event.target as HTMLSelectElement).value); }
  protected stageLabel(value?: string): string { return value ? STAGE_LABELS[value] ?? value : '未分类阶段'; }
  protected categoryLabel(value: ArtifactCategory): string { return CATEGORY_LABELS[value]; }
  protected fileSize(bytes?: number): string {
    if (!bytes) return '大小未知';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  }
  protected isImage(asset: CatalogAsset): boolean { return asset.media_type.startsWith('image/'); }
  protected isModel(asset: CatalogAsset): boolean { return asset.viewer === 'model3d' || asset.media_type.startsWith('model/'); }
  protected isVideo(asset: CatalogAsset): boolean { return asset.media_type.startsWith('video/'); }
  protected isAudio(asset: CatalogAsset): boolean { return asset.media_type.startsWith('audio/'); }
  protected isPdf(asset: CatalogAsset): boolean { return asset.media_type === 'application/pdf'; }
  protected isText(asset: CatalogAsset): boolean {
    return asset.viewer === 'text' || asset.media_type.startsWith('text/') || asset.media_type === 'application/json';
  }

  protected async select(asset: CatalogAsset): Promise<void> {
    this.selectedId.set(asset.asset_id);
    this.textPreview.set(null);
    if (!this.isText(asset) || !asset.view_url) return;
    this.textPreviewLoading.set(true);
    try {
      const response = await fetch(asset.view_url);
      if (!response.ok) throw new Error(`${response.status}`);
      this.textPreview.set(await response.text());
    } catch {
      this.textPreview.set('无法在页面中读取此文本产物，请使用下载按钮查看完整文件。');
    } finally {
      this.textPreviewLoading.set(false);
    }
  }

  private async load(runId: string): Promise<void> {
    const version = ++this.requestVersion;
    this.loading.set(true);
    this.error.set(null);
    try {
      const manifest = await this.client.getManifest(runId);
      if (version !== this.requestVersion) return;
      const preferredIds = new Set(Object.values(manifest.preferred_assets ?? {}).filter(Boolean));
      const assets = manifest.assets.map((asset) => ({
        ...asset,
        preferred: preferredIds.has(asset.asset_id),
        category: this.classify(asset, preferredIds.has(asset.asset_id)),
      }));
      this.assets.set(assets);
      const initial = assets.find((asset) => asset.asset_id === manifest.preferred_assets?.model) ?? assets.find((asset) => asset.preferred) ?? assets[0];
      this.selectedId.set(initial?.asset_id ?? null);
      if (initial) void this.select(initial);
    } catch (error) {
      if (version !== this.requestVersion) return;
      this.error.set(error instanceof Error ? error.message : '全部产物加载失败');
    } finally {
      if (version === this.requestVersion) this.loading.set(false);
    }
  }

  private classify(asset: BffAsset, preferred: boolean): CatalogAsset['category'] {
    const role = (asset.artifact_role ?? '').toLowerCase();
    const label = asset.label.toLowerCase();
    if (preferred) return 'final';
    if (asset.viewer === 'model3d' || asset.media_type.startsWith('model/')) return 'model';
    if (role.includes('texture') || label.includes('texture') || label.includes('albedo')) return 'texture';
    if (role.includes('printable') || role.includes('dieline') || /layout|blueprint|cut_plan|\.pdf|\.svg|\.dxf/.test(label)) return 'printable';
    if (asset.media_type.startsWith('image/') || asset.media_type.startsWith('video/')) return 'image';
    if (role.includes('bundle') || label.endsWith('.zip')) return 'package';
    if (asset.viewer === 'text' || asset.media_type.startsWith('text/') || asset.media_type === 'application/json') return 'report';
    return 'other';
  }
}
