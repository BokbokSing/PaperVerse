import { TestBed } from '@angular/core/testing';

import { ArtifactViewerData } from './artifact-viewer-data';
import { ArtifactViewerComponent } from './artifact-viewer';

const DATA = {
  id: 'viewer-test',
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
  materials: [],
  difficulty: 2,
  estimatedMinutes: 45,
  statusLabel: '候选',
  manufacturability: 95,
  manufacturabilityLabel: '易拼接',
  partMap: {
    defaultPartId: 'body',
    parts: [
      {
        id: 'body',
        label: '主体',
        modelHotspot: { x: 50, y: 50 },
        blueprintHotspot: { x: 50, y: 50 },
        highlightColor: '#f00',
      },
    ],
  },
} satisfies ArtifactViewerData;

describe('ArtifactViewerComponent', () => {
  it('emits mode and proposal actions without treating preview as confirmation', () => {
    const fixture = TestBed.createComponent(ArtifactViewerComponent);
    fixture.componentRef.setInput('data', DATA);
    const modeChanged = vi.fn();
    const confirmed = vi.fn();
    fixture.componentInstance.modeChange.subscribe(modeChanged);
    fixture.componentInstance.confirmRequested.subscribe(confirmed);
    fixture.detectChanges();

    expect(confirmed).not.toHaveBeenCalled();
    const infoButton = [...fixture.nativeElement.querySelectorAll('[role="radio"]')].find(
      (button: HTMLElement) => button.textContent?.includes('信息模式'),
    ) as HTMLButtonElement;
    infoButton.click();
    expect(modeChanged).toHaveBeenCalledWith('info');
    (
      fixture.nativeElement.querySelector('.artifact-viewer__button--primary') as HTMLButtonElement
    ).click();
    expect(confirmed).toHaveBeenCalledOnce();
  });

  it('keeps proposal actions disabled while confirmation is pending', () => {
    const fixture = TestBed.createComponent(ArtifactViewerComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.componentRef.setInput('busy', true);
    fixture.detectChanges();

    const buttons = Array.from(
      fixture.nativeElement.querySelectorAll('.artifact-viewer__actions button'),
    ) as HTMLButtonElement[];
    expect(buttons.every((button) => button.disabled)).toBe(true);
  });

  it('exposes gallery file and collection actions without proposal controls', () => {
    const fixture = TestBed.createComponent(ArtifactViewerComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.componentRef.setInput('context', 'gallery');
    const printed = vi.fn();
    const shared = vi.fn();
    const remade = vi.fn();
    const allArtifacts = vi.fn();
    fixture.componentInstance.printRequested.subscribe(printed);
    fixture.componentInstance.shareRequested.subscribe(shared);
    fixture.componentInstance.remakeRequested.subscribe(remade);
    fixture.componentInstance.allArtifactsRequested.subscribe(allArtifacts);
    fixture.detectChanges();

    (fixture.nativeElement.querySelector('[aria-label="打印 3D 模型预览"]') as HTMLElement).click();
    expect(printed).toHaveBeenCalledWith('model');
    const download = fixture.nativeElement.querySelector(
      '[data-download-target="model"]',
    ) as HTMLAnchorElement;
    expect(download.getAttribute('href')).toBe('/model-download.png');
    expect(download.hasAttribute('download')).toBe(true);
    expect(fixture.nativeElement.querySelector('[aria-label="关闭作品详情"]')).toBeTruthy();
    expect(fixture.nativeElement.querySelector('[aria-label="关闭方案预览"]')).toBeNull();

    const actionButtons = fixture.nativeElement.querySelectorAll(
      '.artifact-viewer__actions button',
    );
    (actionButtons[0] as HTMLButtonElement).click();
    (actionButtons[1] as HTMLButtonElement).click();
    (actionButtons[2] as HTMLButtonElement).click();
    expect(allArtifacts).toHaveBeenCalledOnce();
    expect(shared).toHaveBeenCalledOnce();
    expect(remade).toHaveBeenCalledOnce();
  });
});
