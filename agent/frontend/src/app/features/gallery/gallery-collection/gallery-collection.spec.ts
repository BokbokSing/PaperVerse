import { TestBed } from '@angular/core/testing';

import { Artifact, GalleryDisplayItem } from '../../../core/models';
import { GalleryArtifactOpenRequest, GalleryCollectionComponent } from './gallery-collection';

const interactiveArtifact: Artifact = {
  id: 'artifact-history',
  title: '历史苹果',
  titleEn: 'Apple',
  status: 'complete',
  thumbnail: '/apple.png',
  modelImage: '/model.png',
  blueprintImage: '/blueprint.png',
  modelDownload: '/model-download.png',
  blueprintDownload: '/blueprint-download.png',
  difficulty: 2,
  estimatedMinutes: 45,
  completedAt: '2026-07-19T00:00:00.000Z',
  description: '历史作品',
  summary: '历史苹果作品',
  materials: [],
  manufacturability: 95,
  manufacturabilityLabel: '易制作',
  partMap: {
    defaultPartId: 'body',
    parts: [
      {
        id: 'body',
        label: '主体',
        modelHotspot: { x: 50, y: 50 },
        blueprintHotspot: { x: 50, y: 50 },
        highlightColor: '#fff',
      },
    ],
  },
  galleryPlacement: { x: 46, y: 58, width: 34, rotation: -3, layer: 4 },
  isInteractive: true,
  isUnread: true,
};

const staticArtifact: Artifact = {
  ...interactiveArtifact,
  id: 'artifact-static',
  title: '静态作品',
  galleryPlacement: { x: 8, y: 8, width: 20, rotation: 0, layer: 1 },
  isInteractive: false,
  isUnread: false,
};

const displayItems: readonly GalleryDisplayItem[] = [
  {
    id: 'display-banana',
    image: '/banana.png',
    alt: '香蕉纸模',
    galleryPlacement: { x: 19, y: 13, width: 32, rotation: 5, layer: 3 },
  },
];

describe('GalleryCollectionComponent', () => {
  it('renders fixture placement while exposing affordance only for interactive artifacts', () => {
    const fixture = TestBed.createComponent(GalleryCollectionComponent);
    fixture.componentRef.setInput('artifacts', [interactiveArtifact, staticArtifact]);
    fixture.componentRef.setInput('displayItems', displayItems);
    fixture.detectChanges();

    const display = fixture.nativeElement.querySelector('[data-display-id="display-banana"]');
    expect(display.style.left).toBe('19%');
    expect(display.style.top).toBe('13%');
    expect(display.querySelector('button')).toBeNull();

    const interactive = fixture.nativeElement.querySelector(
      '[data-artifact-id="artifact-history"]',
    );
    expect(interactive.tagName).toBe('BUTTON');
    expect(interactive.getAttribute('aria-label')).toBe('第1件，打开历史苹果作品详情');
    expect(interactive.querySelector('.gallery-collection__rank')?.textContent).toContain('1');

    const staticItem = fixture.nativeElement.querySelector('[data-artifact-id="artifact-static"]');
    expect(staticItem.tagName).toBe('DIV');
    expect(staticItem.getAttribute('role')).toBe('listitem');
  });

  it('emits the artifact ID and exact trigger element', () => {
    const fixture = TestBed.createComponent(GalleryCollectionComponent);
    fixture.componentRef.setInput('artifacts', [interactiveArtifact]);
    fixture.componentRef.setInput('displayItems', []);
    const requests: GalleryArtifactOpenRequest[] = [];
    fixture.componentInstance.artifactSelected.subscribe((request) => requests.push(request));
    fixture.detectChanges();

    const button = fixture.nativeElement.querySelector(
      '[data-artifact-id="artifact-history"]',
    ) as HTMLButtonElement;
    button.click();
    expect(requests).toEqual([{ artifactId: 'artifact-history', trigger: button }]);
  });
});
