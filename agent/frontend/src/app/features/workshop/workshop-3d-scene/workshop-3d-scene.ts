import { isPlatformBrowser } from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  NgZone,
  OnDestroy,
  PLATFORM_ID,
  ViewEncapsulation,
  computed,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';

import { AgentTask } from '../../../core/models';
import { MAX_VISIBLE_WORKSHOP_AGENTS } from './workshop-scene-layout';
import type {
  WorkshopThreeEngine,
  WorkshopThreeLoadState,
  WorkshopThreeMode,
} from './workshop-three-engine';

export interface WorkshopAgentActivation {
  readonly agentId: string;
  readonly trigger: HTMLElement;
}

const WORKSHOP_MODEL_URL = '/assets/models/workshop-v2/workshop-with-furnitures.glb';

@Component({
  selector: 'pv-workshop-3d-scene',
  templateUrl: './workshop-3d-scene.html',
  styleUrl: './workshop-3d-scene.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
  encapsulation: ViewEncapsulation.None,
})
export class Workshop3dSceneComponent implements AfterViewInit, OnDestroy {
  readonly sessionId = input.required<string>();
  readonly agents = input.required<readonly AgentTask[]>();
  readonly mode = input<WorkshopThreeMode>('embedded');
  readonly paused = input(false);
  readonly highlightedAgentId = input<string | null>(null);
  readonly selectedAgentId = input<string | null>(null);
  readonly agentActivated = output<WorkshopAgentActivation>();
  readonly agentHovered = output<string | null>();
  readonly loadStateChange = output<WorkshopThreeLoadState>();

  protected readonly loadState = signal<WorkshopThreeLoadState>('loading');
  protected readonly visibleAgents = computed(() =>
    this.agents().slice(0, MAX_VISIBLE_WORKSHOP_AGENTS),
  );
  protected readonly sceneLabel = computed(() =>
    this.mode() === 'fullscreen'
      ? '可交互的 Paperverse 3D Agent 工坊全景'
      : 'Paperverse 3D Agent 工坊预览',
  );

  private readonly stage = viewChild.required<ElementRef<HTMLElement>>('stage');
  private readonly engine = signal<WorkshopThreeEngine | null>(null);
  private readonly zone = inject(NgZone);
  private readonly platformId = inject(PLATFORM_ID);
  private resizeObserver: ResizeObserver | null = null;
  private removeWindowResizeListener: (() => void) | null = null;
  private destroyed = false;

  constructor() {
    effect(() => {
      const engine = this.engine();
      const sessionId = this.sessionId();
      const agents = this.agents();
      const paused = this.paused();
      const highlightedAgentId = this.highlightedAgentId();
      const selectedAgentId = this.selectedAgentId();
      if (!engine) {
        return;
      }
      engine.updateAgents(sessionId, agents);
      engine.setPaused(paused);
      engine.setHighlightedAgent(highlightedAgentId);
      engine.setSelectedAgent(selectedAgentId, Boolean(selectedAgentId));
    });
  }

  ngAfterViewInit(): void {
    if (!isPlatformBrowser(this.platformId) || this.shouldSkipInteractiveScene()) {
      this.updateLoadState('unavailable');
      return;
    }
    this.observeSize();
    void this.initializeEngine();
  }

  ngOnDestroy(): void {
    this.destroyed = true;
    this.resizeObserver?.disconnect();
    this.removeWindowResizeListener?.();
    this.engine()?.dispose();
    this.engine.set(null);
  }

  resetView(): void {
    this.engine()?.resetView();
  }

  focusAgent(agentId: string): void {
    this.engine()?.setHighlightedAgent(agentId);
  }

  focusAgentControl(agentId: string): void {
    const control = Array.from(
      this.stage().nativeElement.querySelectorAll<HTMLButtonElement>('[data-scene-agent-control]'),
    ).find((candidate) => candidate.dataset['sceneAgentControl'] === agentId);
    control?.focus();
  }

  clearAgentFocus(agentId: string): void {
    if (this.highlightedAgentId() !== agentId) {
      this.engine()?.setHighlightedAgent(null);
    }
  }

  protected activateFromControl(event: Event, agentId: string): void {
    this.agentActivated.emit({ agentId, trigger: event.currentTarget as HTMLElement });
  }

  private async initializeEngine(): Promise<void> {
    await this.zone.runOutsideAngular(async () => {
      let createdEngine: WorkshopThreeEngine | null = null;
      try {
        const { WorkshopThreeEngine } = await import('./workshop-three-engine');
        if (this.destroyed) {
          return;
        }
        createdEngine = new WorkshopThreeEngine({
          host: this.stage().nativeElement,
          mode: this.mode(),
          modelUrl: WORKSHOP_MODEL_URL,
          reducedMotion: window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false,
          onAgentActivated: (agentId) => {
            this.zone.run(() => {
              this.agentActivated.emit({ agentId, trigger: this.stage().nativeElement });
            });
          },
          onAgentHovered: (agentId) => {
            this.zone.run(() => this.agentHovered.emit(agentId));
          },
          onLoadStateChange: (state) => {
            this.zone.run(() => this.updateLoadState(state));
          },
        });
        this.engine.set(createdEngine);
        this.resizeEngine();
        await createdEngine.initialize(this.sessionId(), this.agents());
        if (this.destroyed) {
          createdEngine.dispose();
          return;
        }
        createdEngine.setPaused(this.paused());
        createdEngine.setHighlightedAgent(this.highlightedAgentId());
        createdEngine.setSelectedAgent(this.selectedAgentId(), Boolean(this.selectedAgentId()));
        this.resizeEngine();
      } catch {
        createdEngine?.dispose();
        if (this.engine() === createdEngine) {
          this.engine.set(null);
        }
        if (!this.destroyed) {
          this.zone.run(() => this.updateLoadState('unavailable'));
        }
      }
    });
  }

  private observeSize(): void {
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resizeEngine());
      this.resizeObserver.observe(this.stage().nativeElement);
      return;
    }
    const listener = (): void => this.resizeEngine();
    window.addEventListener('resize', listener);
    this.removeWindowResizeListener = () => window.removeEventListener('resize', listener);
  }

  private resizeEngine(): void {
    const bounds = this.stage().nativeElement.getBoundingClientRect();
    this.engine()?.resize(bounds.width, bounds.height);
  }

  private updateLoadState(state: WorkshopThreeLoadState): void {
    this.loadState.set(state);
    this.loadStateChange.emit(state);
  }

  private shouldSkipInteractiveScene(): boolean {
    if (typeof window.WebGLRenderingContext === 'undefined') {
      return true;
    }
    const navigatorWithMemory = window.navigator as Navigator & { readonly deviceMemory?: number };
    const hasVeryLimitedHardware =
      (navigatorWithMemory.deviceMemory ?? Number.POSITIVE_INFINITY) <= 2 &&
      (navigatorWithMemory.hardwareConcurrency ?? Number.POSITIVE_INFINITY) <= 2;
    const prefersReducedData =
      window.matchMedia?.('(prefers-reduced-data: reduce)').matches ?? false;
    return hasVeryLimitedHardware || prefersReducedData;
  }
}
