import { TestBed } from '@angular/core/testing';

import { ArtifactViewerData } from '../artifact-viewer-data';
import { LinkedPreviewComponent } from './linked-preview';

const DATA: ArtifactViewerData = {
  id: 'viewer-test',
  eyebrow: '测试',
  title: '方案 B',
  titleEn: 'Test',
  modelImage: '/assets/downloads/paperverse-apple-model.png',
  modelAlt: '3D 模型',
  modelDownload: '/model-download.png',
  blueprintImage: '/assets/downloads/paperverse-apple-blueprint.png',
  blueprintAlt: '2D 图纸',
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
        blueprintHotspot: { x: 45, y: 45 },
        highlightColor: '#f00',
      },
      {
        id: 'leaf',
        label: '叶片',
        modelHotspot: { x: 40, y: 20 },
        blueprintHotspot: { x: 70, y: 20 },
        highlightColor: '#0f0',
      },
    ],
  },
};

describe('LinkedPreviewComponent', () => {
  it('synchronizes hotspot selection and caps the visual tilt', () => {
    const fixture = TestBed.createComponent(LinkedPreviewComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.componentRef.setInput('selectedPartId', 'body');
    const selected = vi.fn();
    fixture.componentInstance.selectedPartIdChange.subscribe(selected);
    fixture.detectChanges();

    const leaf = fixture.nativeElement.querySelector(
      '[aria-label="在 2D 图纸中选择叶片"]',
    ) as HTMLButtonElement;
    leaf.click();
    expect(selected).toHaveBeenCalledWith('leaf');

    const surface = fixture.nativeElement.querySelector('[data-model-drag-surface]');
    surface.dispatchEvent(
      new PointerEvent('pointerdown', { button: 0, pointerId: 1, clientX: 10, clientY: 10 }),
    );
    surface.dispatchEvent(
      new PointerEvent('pointermove', { pointerId: 1, clientX: 200, clientY: -200 }),
    );
    fixture.detectChanges();
    const transform = (
      fixture.nativeElement.querySelector('.linked-preview__canvas--model img') as HTMLElement
    ).style.transform;
    expect(transform).toContain('rotateX(2.16deg)');
    expect(transform).toContain('rotateY(2.16deg)');
  });

  it('keeps file actions opt-in and emits the selected print target', () => {
    const fixture = TestBed.createComponent(LinkedPreviewComponent);
    fixture.componentRef.setInput('data', DATA);
    fixture.componentRef.setInput('selectedPartId', 'body');
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('[data-download-target]')).toBeNull();

    fixture.componentRef.setInput('fileActionsEnabled', true);
    const printed = vi.fn();
    fixture.componentInstance.printRequested.subscribe(printed);
    fixture.detectChanges();
    (fixture.nativeElement.querySelector('[aria-label="打印 2D 展开图"]') as HTMLElement).click();
    expect(printed).toHaveBeenCalledWith('blueprint');
    expect(fixture.nativeElement.querySelectorAll('[data-download-target]')).toHaveLength(2);
  });
});
