import { Injectable, computed, inject, signal } from '@angular/core';

import {
  BaseView,
  OverlayState,
  ToolNotification,
  ToolTransitionPhase,
  UiToast,
  WorkspaceTool,
} from '../models';
import { RuntimeIdService } from '../utilities/runtime-id.service';

const EMPTY_NOTIFICATIONS: ToolNotification = {
  hasStatusUpdate: false,
  unreadCount: 0,
};

@Injectable({ providedIn: 'root' })
export class UiStore {
  private readonly ids = inject(RuntimeIdService);

  private readonly baseViewState = signal<BaseView>('landing');
  private readonly desktopViewState = signal<'desktop-empty' | 'desktop-active'>('desktop-empty');
  private readonly activeToolState = signal<WorkspaceTool>('desktop');
  private readonly toolPhaseState = signal<ToolTransitionPhase>('idle');
  private readonly pendingToolState = signal<WorkspaceTool | null>(null);
  private readonly toolHandoffState = signal(false);
  private readonly overlayState = signal<OverlayState | null>(null);
  private readonly dropdownOpenState = signal(false);
  private readonly toastState = signal<UiToast | null>(null);
  private readonly notificationsState = signal<ToolNotification>(EMPTY_NOTIFICATIONS);

  readonly baseView = this.baseViewState.asReadonly();
  readonly desktopView = this.desktopViewState.asReadonly();
  readonly activeTool = this.activeToolState.asReadonly();
  readonly toolPhase = this.toolPhaseState.asReadonly();
  readonly pendingTool = this.pendingToolState.asReadonly();
  readonly toolHandoff = this.toolHandoffState.asReadonly();
  readonly highlightedTool = computed(() => this.pendingToolState() ?? this.activeToolState());
  readonly overlay = this.overlayState.asReadonly();
  readonly dropdownOpen = this.dropdownOpenState.asReadonly();
  readonly toast = this.toastState.asReadonly();
  readonly notifications = this.notificationsState.asReadonly();

  enterEmptyWorkspace(): void {
    this.desktopViewState.set('desktop-empty');
    this.baseViewState.set('desktop-empty');
    this.activeToolState.set('desktop');
    this.toolPhaseState.set('idle');
    this.pendingToolState.set(null);
    this.toolHandoffState.set(false);
  }

  enterActiveWorkspace(): void {
    this.desktopViewState.set('desktop-active');
    this.baseViewState.set('desktop-active');
    this.activeToolState.set('desktop');
    this.toolPhaseState.set('idle');
    this.pendingToolState.set(null);
    this.toolHandoffState.set(false);
  }

  setToolState(
    tool: WorkspaceTool,
    phase: ToolTransitionPhase = 'idle',
    pendingTool: WorkspaceTool | null = null,
  ): void {
    this.activeToolState.set(tool);
    this.toolPhaseState.set(phase);
    this.pendingToolState.set(pendingTool);
    this.toolHandoffState.set(false);
    this.baseViewState.set(this.viewForTool(tool));
  }

  requestTool(tool: WorkspaceTool): void {
    const phase = this.toolPhaseState();
    const activeTool = this.activeToolState();
    if (phase !== 'idle') {
      this.pendingToolState.set(tool);
      return;
    }

    if (tool === activeTool) {
      this.markToolViewed(tool);
      return;
    }

    if (activeTool === 'desktop') {
      if (tool === 'tablet' || tool === 'gallery') {
        this.beginToolEntry(tool, false);
      }
      return;
    }

    this.toolPhaseState.set('exiting');
    this.pendingToolState.set(tool);
  }

  completeToolAnimation(): void {
    const phase = this.toolPhaseState();
    if (phase === 'idle') {
      return;
    }

    if (phase === 'entering') {
      const queuedTool = this.pendingToolState();
      this.toolPhaseState.set('idle');
      this.pendingToolState.set(null);
      this.toolHandoffState.set(false);
      if (queuedTool && queuedTool !== this.activeToolState()) {
        this.requestTool(queuedTool);
      }
      return;
    }

    const target = this.pendingToolState() ?? 'desktop';
    this.pendingToolState.set(null);
    if (target === 'desktop') {
      this.activeToolState.set('desktop');
      this.baseViewState.set(this.desktopViewState());
      this.toolPhaseState.set('idle');
      this.toolHandoffState.set(false);
    } else {
      this.beginToolEntry(target, true);
    }
  }

  openOverlay(overlay: OverlayState): void {
    this.overlayState.set(overlay);
    this.dropdownOpenState.set(false);
  }

  updateViewerMode(mode: 'sync' | 'info'): void {
    this.overlayState.update((overlay) =>
      overlay?.type === 'artifact-viewer' ? { ...overlay, mode } : overlay,
    );
  }

  closeOverlay(): void {
    this.overlayState.set(null);
  }

  setDropdownOpen(open: boolean): void {
    this.dropdownOpenState.set(open);
  }

  showToast(toast: Omit<UiToast, 'id'>): string {
    const id = this.ids.next('toast');
    this.toastState.set({ ...toast, id });
    return id;
  }

  dismissToast(id?: string): void {
    if (!id || this.toastState()?.id === id) {
      this.toastState.set(null);
    }
  }

  loadDemoNotifications(): void {
    this.notificationsState.set({ hasStatusUpdate: false, unreadCount: 1 });
  }

  flagWorkshopStatusUpdate(): void {
    this.notificationsState.update((notifications) => ({
      ...notifications,
      hasStatusUpdate: true,
    }));
  }

  clearWorkshopStatusUpdate(): void {
    this.notificationsState.update((notifications) => ({
      ...notifications,
      hasStatusUpdate: false,
    }));
  }

  incrementGalleryUnread(count = 1): void {
    this.notificationsState.update((notifications) => ({
      ...notifications,
      unreadCount: Math.max(0, notifications.unreadCount + count),
    }));
  }

  clearGalleryUnread(): void {
    this.notificationsState.update((notifications) => ({ ...notifications, unreadCount: 0 }));
  }

  returnToLanding(): void {
    this.baseViewState.set('landing');
    this.desktopViewState.set('desktop-empty');
    this.activeToolState.set('desktop');
    this.toolPhaseState.set('idle');
    this.pendingToolState.set(null);
    this.toolHandoffState.set(false);
    this.overlayState.set(null);
    this.dropdownOpenState.set(false);
    this.toastState.set(null);
    this.notificationsState.set(EMPTY_NOTIFICATIONS);
  }

  private beginToolEntry(tool: Exclude<WorkspaceTool, 'desktop'>, handoff: boolean): void {
    this.activeToolState.set(tool);
    this.baseViewState.set(this.viewForTool(tool));
    this.toolPhaseState.set('entering');
    this.pendingToolState.set(null);
    this.toolHandoffState.set(handoff);
    this.markToolViewed(tool);
  }

  private markToolViewed(tool: WorkspaceTool): void {
    if (tool === 'tablet') {
      this.clearWorkshopStatusUpdate();
    } else if (tool === 'gallery') {
      this.clearGalleryUnread();
    }
  }

  private viewForTool(tool: WorkspaceTool): BaseView {
    return tool === 'desktop'
      ? this.desktopViewState()
      : tool === 'tablet'
        ? 'tablet-status'
        : 'gallery-collection';
  }
}
