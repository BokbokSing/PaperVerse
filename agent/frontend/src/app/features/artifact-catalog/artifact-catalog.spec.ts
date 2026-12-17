import { TestBed } from '@angular/core/testing';
import { vi } from 'vitest';

import { ProductBffClient } from '../../core/adapters/product-bff/product-bff.client';
import { ArtifactCatalogComponent } from './artifact-catalog';

describe('ArtifactCatalogComponent', () => {
  it('loads the complete manifest and switches the preview when an artifact is selected', async () => {
    const client = {
      getManifest: vi.fn().mockResolvedValue({
        preferred_assets: { model: 'model-1' },
        assets: [
          {
            asset_id: 'model-1', label: 'model/textured.glb', media_type: 'model/gltf-binary',
            viewer: 'model3d', view_url: '/model.glb', download_url: '/model-download', stage: 'inspect_3d',
          },
          {
            asset_id: 'texture-1', label: 'model/texture_atlas.png', media_type: 'image/png',
            viewer: 'image', view_url: '/texture.png', download_url: '/texture-download', stage: 'inspect_3d',
            artifact_role: 'texture_map',
          },
        ],
      }),
    };
    await TestBed.configureTestingModule({
      providers: [{ provide: ProductBffClient, useValue: client }],
    }).compileComponents();
    const fixture = TestBed.createComponent(ArtifactCatalogComponent);
    fixture.componentRef.setInput('runId', 'run-test');
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();

    const buttons = fixture.nativeElement.querySelectorAll('.artifact-catalog__list > button');
    expect(buttons).toHaveLength(2);
    (buttons[1] as HTMLButtonElement).click();
    fixture.detectChanges();

    const image = fixture.nativeElement.querySelector('.artifact-catalog__canvas img') as HTMLImageElement;
    expect(image?.getAttribute('src')).toBe('/texture.png');
  });
});
