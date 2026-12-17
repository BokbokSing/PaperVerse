import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  NgZone,
  OnDestroy,
  inject,
  input,
  signal,
  viewChild,
} from '@angular/core';

@Component({
  selector: 'pv-glb-thumbnail',
  templateUrl: './glb-thumbnail.html',
  styleUrl: './glb-thumbnail.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GlbThumbnailComponent implements AfterViewInit, OnDestroy {
  readonly modelUrl = input.required<string>();
  readonly fallbackUrl = input.required<string>();
  readonly alt = input.required<string>();

  protected readonly snapshotUrl = signal<string | null>(null);
  protected readonly failed = signal(false);
  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly host = inject(ElementRef<HTMLElement>);
  private readonly zone = inject(NgZone);
  private observer: IntersectionObserver | null = null;
  private started = false;
  private destroyed = false;

  ngAfterViewInit(): void {
    if (typeof IntersectionObserver === 'undefined') {
      this.start();
      return;
    }
    this.observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) this.start();
      },
      { rootMargin: '160px' },
    );
    this.observer.observe(this.host.nativeElement);
  }

  ngOnDestroy(): void {
    this.destroyed = true;
    this.observer?.disconnect();
  }

  private start(): void {
    if (this.started) return;
    this.started = true;
    this.observer?.disconnect();
    this.zone.runOutsideAngular(() => void this.renderSnapshot());
  }

  private async renderSnapshot(): Promise<void> {
    try {
      const [three, { GLTFLoader }] = await Promise.all([
        import('three'),
        import('three/addons/loaders/GLTFLoader.js'),
      ]);
      const canvas = this.canvas().nativeElement;
      const renderer = new three.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
      });
      renderer.setPixelRatio(1);
      renderer.setSize(320, 320, false);
      renderer.outputColorSpace = three.SRGBColorSpace;
      renderer.toneMapping = three.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.05;

      const scene = new three.Scene();
      scene.background = new three.Color('#173a35');
      scene.add(new three.HemisphereLight(0xffffff, 0x29413c, 2.4));
      const keyLight = new three.DirectionalLight(0xffffff, 3.2);
      keyLight.position.set(4, 7, 6);
      scene.add(keyLight);
      const fillLight = new three.DirectionalLight(0xb7e2d8, 1.6);
      fillLight.position.set(-5, 2, -4);
      scene.add(fillLight);

      const gltf = await new GLTFLoader().loadAsync(this.modelUrl());
      if (this.destroyed) {
        renderer.dispose();
        return;
      }
      scene.add(gltf.scene);
      const bounds = new three.Box3().setFromObject(gltf.scene);
      const center = bounds.getCenter(new three.Vector3());
      const size = bounds.getSize(new three.Vector3());
      gltf.scene.position.sub(center);
      const radius = Math.max(size.x, size.y, size.z, 0.1);
      const camera = new three.PerspectiveCamera(36, 1, radius / 100, radius * 100);
      camera.position.set(radius * 1.35, radius * 0.9, radius * 1.8);
      camera.lookAt(0, 0, 0);
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
      const snapshot = canvas.toDataURL('image/png');
      renderer.dispose();
      this.zone.run(() => this.snapshotUrl.set(snapshot));
    } catch {
      if (!this.destroyed) this.zone.run(() => this.failed.set(true));
    }
  }
}
