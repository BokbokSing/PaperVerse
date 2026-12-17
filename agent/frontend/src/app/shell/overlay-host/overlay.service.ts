import { DOCUMENT } from '@angular/common';
import { Injectable, TemplateRef, inject, signal } from '@angular/core';

export type OverlayCloseReason = 'escape' | 'backdrop' | 'close-button' | 'action' | 'replace';
export type OverlayPhase = 'entering' | 'open' | 'leaving';
export type OverlaySize = 'compact' | 'account' | 'default' | 'wide' | 'fullscreen';

export interface OverlayConfig {
  readonly id: string;
  readonly ariaLabel: string;
  readonly template: TemplateRef<unknown>;
  readonly trigger?: HTMLElement | null;
  readonly size?: OverlaySize;
  readonly closeOnBackdrop?: boolean;
  readonly canClose?: (reason: OverlayCloseReason) => boolean;
  readonly onClosed?: (reason: OverlayCloseReason) => void;
}

export interface OverlayRenderState {
  readonly instanceId: number;
  readonly config: OverlayConfig;
  readonly phase: OverlayPhase;
}

@Injectable({ providedIn: 'root' })
export class OverlayService {
  private readonly document = inject(DOCUMENT);
  private readonly currentState = signal<OverlayRenderState | null>(null);
  private sequence = 0;
  private animationFrame: number | null = null;
  private closeTimer: number | null = null;

  readonly state = this.currentState.asReadonly();

  open(config: OverlayConfig): void {
    const existing = this.currentState();
    if (existing) {
      this.finishClose(existing, 'replace', false);
    }

    const next: OverlayRenderState = {
      instanceId: ++this.sequence,
      config,
      phase: 'entering',
    };
    this.document.body.classList.add('pv-overlay-open');
    this.currentState.set(next);

    const view = this.document.defaultView;
    if (!view) {
      this.currentState.set({ ...next, phase: 'open' });
      return;
    }

    this.animationFrame = view.requestAnimationFrame(() => {
      this.animationFrame = null;
      const active = this.currentState();
      if (active?.instanceId === next.instanceId && active.phase === 'entering') {
        this.currentState.set({ ...active, phase: 'open' });
      }
    });
  }

  requestClose(reason: OverlayCloseReason = 'action'): boolean {
    const active = this.currentState();
    if (!active || active.phase === 'leaving') {
      return false;
    }
    if (reason === 'backdrop' && active.config.closeOnBackdrop === false) {
      return false;
    }
    if (active.config.canClose && !active.config.canClose(reason)) {
      return false;
    }

    this.cancelAnimationFrame();
    const leaving = { ...active, phase: 'leaving' as const };
    this.currentState.set(leaving);

    const view = this.document.defaultView;
    if (!view) {
      this.finishClose(leaving, reason, true);
      return true;
    }

    const duration = this.prefersReducedMotion() ? 1 : 180;
    this.closeTimer = view.setTimeout(() => {
      this.closeTimer = null;
      const current = this.currentState();
      if (current?.instanceId === leaving.instanceId && current.phase === 'leaving') {
        this.finishClose(current, reason, true);
      }
    }, duration);
    return true;
  }

  forceClose(reason: OverlayCloseReason = 'action'): void {
    const active = this.currentState();
    if (active) {
      this.finishClose(active, reason, true);
    }
  }

  private finishClose(
    state: OverlayRenderState,
    reason: OverlayCloseReason,
    restoreFocus: boolean,
  ): void {
    this.cancelTimers();
    const current = this.currentState();
    if (current?.instanceId === state.instanceId) {
      this.currentState.set(null);
    }
    this.document.body.classList.remove('pv-overlay-open');

    state.config.onClosed?.(reason);
    if (restoreFocus && state.config.trigger?.isConnected) {
      const view = this.document.defaultView;
      view?.setTimeout(() => state.config.trigger?.focus({ preventScroll: true }), 0);
    }
  }

  private prefersReducedMotion(): boolean {
    const view = this.document.defaultView;
    return view?.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
  }

  private cancelTimers(): void {
    this.cancelAnimationFrame();
    const view = this.document.defaultView;
    if (view && this.closeTimer !== null) {
      view.clearTimeout(this.closeTimer);
    }
    this.closeTimer = null;
  }

  private cancelAnimationFrame(): void {
    const view = this.document.defaultView;
    if (view && this.animationFrame !== null) {
      view.cancelAnimationFrame(this.animationFrame);
    }
    this.animationFrame = null;
  }
}
