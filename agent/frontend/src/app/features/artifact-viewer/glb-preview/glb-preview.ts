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
import type { WebGLRenderer } from 'three';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';

@Component({
  selector: 'pv-glb-preview',
  templateUrl: './glb-preview.html',
  styleUrl: './glb-preview.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GlbPreviewComponent implements AfterViewInit, OnDestroy {
  readonly modelUrl = input.required<string>();
  protected readonly status = signal<'loading' | 'ready' | 'failed'>('loading');

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly host = inject(ElementRef<HTMLElement>);
  private readonly zone = inject(NgZone);
  private renderer: WebGLRenderer | null = null;
  private controls: OrbitControls | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private destroyed = false;

  ngAfterViewInit(): void {
    this.zone.runOutsideAngular(() => void this.initialize());
  }

  ngOnDestroy(): void {
    this.destroyed = true;
    this.resizeObserver?.disconnect();
    this.controls?.dispose();
    this.renderer?.setAnimationLoop(null);
    this.renderer?.dispose();
  }

  private async initialize(): Promise<void> {
    try {
      const [three, { OrbitControls }, { GLTFLoader }] = await Promise.all([
        import('three'),
        import('three/addons/controls/OrbitControls.js'),
        import('three/addons/loaders/GLTFLoader.js'),
      ]);
      const canvas = this.canvas().nativeElement;
      const renderer = new three.WebGLRenderer({ canvas, antialias: true, alpha: false });
      renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
      renderer.outputColorSpace = three.SRGBColorSpace;
      this.renderer = renderer;

      const scene = new three.Scene();
      scene.background = new three.Color('#102725');
      scene.add(new three.AmbientLight(0xffffff, 2.2));
      const keyLight = new three.DirectionalLight(0xffffff, 3.4);
      keyLight.position.set(4, 7, 6);
      scene.add(keyLight);
      const fillLight = new three.DirectionalLight(0x9fd8ca, 1.8);
      fillLight.position.set(-5, 2, -4);
      scene.add(fillLight);

      const camera = new three.PerspectiveCamera(38, 1, 0.01, 1000);
      const gltf = await new GLTFLoader().loadAsync(this.modelUrl());
      if (this.destroyed) return;
      scene.add(gltf.scene);

      const bounds = new three.Box3().setFromObject(gltf.scene);
      const center = bounds.getCenter(new three.Vector3());
      const size = bounds.getSize(new three.Vector3());
      gltf.scene.position.sub(center);
      const radius = Math.max(size.x, size.y, size.z, 0.1);
      camera.near = Math.max(radius / 100, 0.001);
      camera.far = radius * 100;
      camera.position.set(radius * 1.35, radius * 0.9, radius * 1.8);
      camera.updateProjectionMatrix();

      const controls = new OrbitControls(camera, canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.target.set(0, 0, 0);
      controls.update();
      this.controls = controls;

      const resize = () => {
        const { clientWidth: width, clientHeight: height } = this.host.nativeElement;
        if (!width || !height) return;
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      };
      this.resizeObserver = new ResizeObserver(resize);
      this.resizeObserver.observe(this.host.nativeElement);
      resize();
      renderer.setAnimationLoop(() => {
        controls.update();
        renderer.render(scene, camera);
      });
      this.zone.run(() => this.status.set('ready'));
    } catch {
      this.zone.run(() => this.status.set('failed'));
    }
  }
}
