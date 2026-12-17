import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  OnDestroy,
  TemplateRef,
  inject,
  output,
  signal,
  viewChild,
} from '@angular/core';

import { ObjectUrlService } from '../../../shared/utilities/object-url.service';
import { OverlayService } from '../../../shell/overlay-host/overlay.service';
import { LocalImagePreviewComponent } from '../local-image-preview/local-image-preview';

const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
const SUPPORTED_IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);

export interface LocalReferenceImage {
  readonly fileName: string;
  readonly fileSize: number;
  readonly url: string;
  readonly file: File;
}

@Component({
  selector: 'pv-reference-image-picker',
  imports: [LocalImagePreviewComponent],
  templateUrl: './reference-image-picker.html',
  styleUrl: './reference-image-picker.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ReferenceImagePickerComponent implements OnDestroy {
  readonly imageConfirmed = output<LocalReferenceImage>();

  protected readonly preview = signal<LocalReferenceImage | null>(null);
  protected readonly error = signal<string | null>(null);

  private readonly objectUrls = inject(ObjectUrlService);
  private readonly overlays = inject(OverlayService);
  private readonly fileInput = viewChild<ElementRef<HTMLInputElement>>('fileInput');
  private readonly previewTemplate = viewChild<TemplateRef<unknown>>('previewTemplate');
  private trigger: HTMLElement | null = null;
  private transferOnClose = false;

  ngOnDestroy(): void {
    if (this.overlays.state()?.config.id === 'local-image-preview') {
      this.overlays.forceClose('replace');
    }
    this.releasePreview();
  }

  requestFileSelection(trigger: HTMLElement): void {
    const input = this.fileInput()?.nativeElement;
    if (!input) {
      return;
    }
    this.trigger = trigger;
    this.error.set(null);
    input.click();
  }

  protected handleFileSelection(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) {
      this.trigger = null;
      return;
    }

    const trigger = this.trigger;
    this.trigger = null;
    if (!SUPPORTED_IMAGE_TYPES.has(file.type)) {
      this.error.set('请选择 PNG、JPEG、WebP 或 GIF 图片。');
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      this.error.set('图片不能超过 12 MiB。');
      return;
    }

    const template = this.previewTemplate();
    if (!template) {
      this.error.set('图片预览暂时不可用，请重试。');
      return;
    }

    this.releasePreview();
    try {
      this.preview.set({
        fileName: file.name,
        fileSize: file.size,
        url: this.objectUrls.create(file),
        file,
      });
    } catch {
      this.error.set('当前浏览器无法创建本地图片预览。');
      return;
    }

    this.transferOnClose = false;
    this.overlays.open({
      id: 'local-image-preview',
      ariaLabel: '参考图片预览',
      template,
      trigger,
      size: 'compact',
      onClosed: () => this.finishPreview(),
    });
  }

  protected closePreview(): void {
    this.overlays.requestClose('close-button');
  }

  protected confirmPreview(): void {
    this.transferOnClose = true;
    if (!this.overlays.requestClose('action')) {
      this.transferOnClose = false;
    }
  }

  private finishPreview(): void {
    const current = this.preview();
    if (this.transferOnClose && current) {
      this.preview.set(null);
      this.transferOnClose = false;
      this.imageConfirmed.emit(current);
      return;
    }
    this.transferOnClose = false;
    this.releasePreview();
  }

  private releasePreview(): void {
    const current = this.preview();
    if (current) {
      this.objectUrls.revoke(current.url);
      this.preview.set(null);
    }
  }
}
