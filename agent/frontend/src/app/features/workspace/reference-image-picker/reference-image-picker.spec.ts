import { TestBed } from '@angular/core/testing';

import { ObjectUrlService } from '../../../shared/utilities/object-url.service';
import { OverlayService } from '../../../shell/overlay-host/overlay.service';
import { ReferenceImagePickerComponent } from './reference-image-picker';

describe('ReferenceImagePickerComponent', () => {
  const objectUrls = {
    create: vi.fn(() => 'blob:paperverse-preview'),
    revoke: vi.fn(),
  };

  beforeEach(() => {
    objectUrls.create.mockClear();
    objectUrls.revoke.mockClear();
    TestBed.configureTestingModule({
      providers: [{ provide: ObjectUrlService, useValue: objectUrls }],
    });
  });

  it('rejects unsupported or oversized files before creating an object URL', () => {
    const fixture = TestBed.createComponent(ReferenceImagePickerComponent);
    fixture.detectChanges();
    const input = fixture.nativeElement.querySelector('input[type="file"]') as HTMLInputElement;

    Object.defineProperty(input, 'files', {
      configurable: true,
      value: [new File(['text'], 'notes.txt', { type: 'text/plain' })],
    });
    input.dispatchEvent(new Event('change'));
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('[role="alert"]')?.textContent).toContain('PNG');

    Object.defineProperty(input, 'files', {
      configurable: true,
      value: [{ name: 'huge.png', type: 'image/png', size: 13 * 1024 * 1024 }],
    });
    input.dispatchEvent(new Event('change'));
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('[role="alert"]')?.textContent).toContain('12 MiB');
    expect(objectUrls.create).not.toHaveBeenCalled();
  });

  it('transfers a confirmed object URL to the parent without revoking it', () => {
    const fixture = TestBed.createComponent(ReferenceImagePickerComponent);
    const confirmed = vi.fn();
    fixture.componentInstance.imageConfirmed.subscribe(confirmed);
    fixture.detectChanges();
    const input = fixture.nativeElement.querySelector('input[type="file"]') as HTMLInputElement;
    Object.defineProperty(input, 'files', {
      configurable: true,
      value: [new File(['png'], 'apple.png', { type: 'image/png' })],
    });

    input.dispatchEvent(new Event('change'));
    fixture.detectChanges();
    expect(TestBed.inject(OverlayService).state()?.config.id).toBe('local-image-preview');

    const component = fixture.componentInstance as unknown as { confirmPreview(): void };
    component.confirmPreview();
    TestBed.inject(OverlayService).forceClose('action');

    expect(confirmed).toHaveBeenCalledWith(expect.objectContaining({
      fileName: 'apple.png',
      fileSize: 3,
      url: 'blob:paperverse-preview',
      file: expect.any(File),
    }));
    expect(objectUrls.revoke).not.toHaveBeenCalled();
  });

  it('revokes a cancelled preview URL', () => {
    const fixture = TestBed.createComponent(ReferenceImagePickerComponent);
    fixture.detectChanges();
    const input = fixture.nativeElement.querySelector('input[type="file"]') as HTMLInputElement;
    Object.defineProperty(input, 'files', {
      configurable: true,
      value: [new File(['png'], 'apple.png', { type: 'image/png' })],
    });

    input.dispatchEvent(new Event('change'));
    TestBed.inject(OverlayService).forceClose('close-button');

    expect(objectUrls.revoke).toHaveBeenCalledWith('blob:paperverse-preview');
  });
});
