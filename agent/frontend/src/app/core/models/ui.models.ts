export type BaseView =
  'landing' | 'desktop-empty' | 'desktop-active' | 'tablet-status' | 'gallery-collection';
export type WorkspaceTool = 'desktop' | 'tablet' | 'gallery';
export type ToolTransitionPhase = 'idle' | 'exiting' | 'entering';
export type OverlayType = 'profile' | 'settings' | 'tablet-scene' | 'artifact-viewer' | 'artifact-catalog';
export type ArtifactViewerContext = 'proposal' | 'gallery';
export type ArtifactViewerMode = 'sync' | 'info';

export interface OverlayState {
  readonly type: OverlayType;
  readonly context?: ArtifactViewerContext;
  readonly mode?: ArtifactViewerMode;
  readonly entityId?: string;
}

export interface ToolNotification {
  readonly hasStatusUpdate: boolean;
  readonly unreadCount: number;
}

export interface UiToast {
  readonly id: string;
  readonly message: string;
  readonly tone: 'success' | 'info' | 'warning' | 'error';
  readonly actionLabel?: string;
}
