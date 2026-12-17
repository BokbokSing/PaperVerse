import { TestBed } from '@angular/core/testing';

import { ArtifactViewerData } from '../artifact-viewer-data';
import { ArtifactInfoComponent } from './artifact-info';

const DATA = {
  id: 'info-test',
  eyebrow: '测试',
  title: '方案 B',
  titleEn: 'Test',
  modelImage: '/model.png',
  modelAlt: '模型',
  modelDownload: '/model-download.png',
  blueprintImage: '/blueprint.png',
  blueprintAlt: '图纸',
  blueprintDownload: '/blueprint-download.png',
  summary: '摘要',
  profileLabel: '方案说明',
  description: '描述',
  blueprintTitle: '展开图',
  blueprintMeta: 'A4',
  materials: [{ label: '纸张', value: '卡纸' }],
  difficulty: 2,
  estimatedMinutes: 45,
  statusLabel: '候选',
  manufacturability: 95,
  manufacturabilityLabel: '易拼接',
  partMap: { defaultPartId: 'body', parts: [] },
} satisfies ArtifactViewerData;

describe('ArtifactInfoComponent', () => {
  it('switches between the 3D and 2D previews without changing artifact data', () => {
    const fixture = TestBed.createComponent(ArtifactInfoComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.detectChanges();

    expect(
      (
        fixture.nativeElement.querySelector(
          '.artifact-info__preview-canvas img',
        ) as HTMLImageElement
      ).src,
    ).toContain('/model.png');
    const blueprintButton = [...fixture.nativeElement.querySelectorAll('[role="radio"]')].find(
      (button: HTMLElement) => button.textContent?.includes('2D 图纸'),
    ) as HTMLButtonElement;
    blueprintButton.click();
    fixture.detectChanges();
    expect(
      (
        fixture.nativeElement.querySelector(
          '.artifact-info__preview-canvas img',
        ) as HTMLImageElement
      ).src,
    ).toContain('/blueprint.png');
  });

  it('exposes the blueprint print and download controls only when enabled', () => {
    const fixture = TestBed.createComponent(ArtifactInfoComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.componentRef.setInput('fileActionsEnabled', true);
    const printed = vi.fn();
    fixture.componentInstance.printRequested.subscribe(printed);
    fixture.detectChanges();

    (fixture.nativeElement.querySelector('[aria-label="打印 2D 展开图"]') as HTMLElement).click();
    expect(printed).toHaveBeenCalledWith('blueprint');
    const download = fixture.nativeElement.querySelector(
      '[data-download-target="blueprint-info"]',
    ) as HTMLAnchorElement;
    expect(download.getAttribute('href')).toBe('/blueprint-download.png');
    expect(download.hasAttribute('download')).toBe(true);
  });

  it('uses the gallery information hierarchy without duplicating proposal material cards', () => {
    const fixture = TestBed.createComponent(ArtifactInfoComponent);
    fixture.componentRef.setInput('data', {
      ...DATA,
      title: '苹果',
      titleEn: 'Apple',
      completedAt: '2024-12-15T10:00:00.000Z',
      profileLabel: '模型介绍 MODEL PROFILE',
      materials: [
        { label: '纸张', value: '160g 铜版纸' },
        { label: '印刷', value: '彩色双面打印' },
        { label: '连接', value: '卡榫拼接' },
      ],
      manufacturabilityLabel: '极易拼接',
    });
    fixture.componentRef.setInput('fileActionsEnabled', true);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('h2').textContent.trim()).toBe('苹果 Apple');
    expect(fixture.nativeElement.querySelector('.artifact-info__facts').textContent).toContain(
      '完成于 2024.12.15',
    );
    expect(fixture.nativeElement.querySelector('.artifact-info__section-title').textContent).toBe(
      '模型介绍 MODEL PROFILE',
    );
    expect(fixture.nativeElement.querySelector('.artifact-info__blueprint').textContent).toContain(
      '推荐使用：160g 铜版纸 / 彩色双面打印 / 卡榫拼接',
    );
    expect(fixture.nativeElement.querySelector('.artifact-info__materials')).toBeNull();
    expect(
      fixture.nativeElement.querySelector('.artifact-info__score--gallery').textContent,
    ).toContain('95%（极易拼接）');
  });
});
