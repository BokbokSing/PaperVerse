import {
  ChangeDetectionStrategy,
  Component,
  OnDestroy,
  TemplateRef,
  computed,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';

import { DOCUMENT } from '@angular/common';

import { BrowserActionsService } from './core/browser/browser-actions.service';
import { ArtifactViewerMode, CreationSession, StickyNote, WorkspaceTool } from './core/models';
import { SettingsStore } from './core/state/settings.store';
import { UiStore } from './core/state/ui.store';
import { WorkspaceStore } from './core/state/workspace.store';
import { ProfileModalComponent } from './features/account/profile-modal/profile-modal';
import { SettingsModalComponent } from './features/account/settings-modal/settings-modal';
import { ArtifactViewerComponent } from './features/artifact-viewer/artifact-viewer';
import { ArtifactCatalogComponent } from './features/artifact-catalog/artifact-catalog';
import {
  ArtifactPreviewTarget,
  ArtifactViewerData,
} from './features/artifact-viewer/artifact-viewer-data';
import {
  GalleryArtifactOpenRequest,
  GalleryCollectionComponent,
} from './features/gallery/gallery-collection/gallery-collection';
import { createGalleryViewerData } from './features/gallery/gallery-viewer-data';
import { LandingComponent } from './features/landing/landing';
import { createProposalViewerData } from './features/proposals/proposal-viewer-data';
import {
  StickyNoteAction,
  StickyNoteEditAction,
  StickyNoteMoveAction,
} from './features/sticky-notes/sticky-note/sticky-note';
import {
  ActiveWorkspaceComponent,
  ProposalOpenRequest,
} from './features/workspace/active-workspace/active-workspace';
import { EmptyWorkspaceComponent } from './features/workspace/empty-workspace/empty-workspace';
import type { ProjectCreationRequest } from './features/workspace/empty-workspace/empty-workspace';
import {
  LocalReferenceImage,
  ReferenceImagePickerComponent,
} from './features/workspace/reference-image-picker/reference-image-picker';
import { WorkshopSceneComponent } from './features/workshop/workshop-scene/workshop-scene';
import {
  WorkshopAgentOpenRequest,
  WorkshopStatusComponent,
} from './features/workshop/workshop-status/workshop-status';
import { ToastComponent } from './shared/components';
import { ObjectUrlService } from './shared/utilities/object-url.service';
import { AppShellComponent } from './shell/app-shell/app-shell';
import {
  MascotCommand,
  MascotGesture,
  MascotPersistentMode,
} from './shell/mascot-guide/mascot-motion';
import { OverlayHostComponent } from './shell/overlay-host/overlay-host';
import { OverlayService } from './shell/overlay-host/overlay.service';
import { UserMenuAction } from './shell/user-dropdown/user-dropdown';

const EMPTY_PROMPTS = [
  '帮我做一个苹果纸模',
  '我有一张参考图，帮我分析',
  '推荐一个适合新手的项目',
] as const;

interface ProposalViewerState {
  readonly sessionId: string;
  readonly proposalId: string;
  readonly mode: ArtifactViewerMode;
  readonly data: ArtifactViewerData;
}

interface GalleryViewerState {
  readonly artifactId: string;
  readonly mode: ArtifactViewerMode;
  readonly data: ArtifactViewerData;
}

interface GalleryPrintState {
  readonly artifactId: string;
  readonly target: ArtifactPreviewTarget;
  readonly title: string;
  readonly label: string;
  readonly image: string;
  readonly imageAlt: string;
  readonly summary: string;
}

interface ArtifactCatalogState {
  readonly runId: string;
  readonly projectTitle: string;
}

interface PendingNoteUndo {
  readonly toastId: string;
  readonly sessionId: string;
  readonly note: StickyNote;
}

@Component({
  selector: 'app-root',
  imports: [
    ActiveWorkspaceComponent,
    AppShellComponent,
    ArtifactViewerComponent,
    ArtifactCatalogComponent,
    EmptyWorkspaceComponent,
    GalleryCollectionComponent,
    LandingComponent,
    OverlayHostComponent,
    ProfileModalComponent,
    ReferenceImagePickerComponent,
    SettingsModalComponent,
    ToastComponent,
    WorkshopSceneComponent,
    WorkshopStatusComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppComponent implements OnDestroy {
  protected readonly ui = inject(UiStore);
  protected readonly workspace = inject(WorkspaceStore);
  protected readonly settings = inject(SettingsStore);
  protected readonly emptyPrompts = EMPTY_PROMPTS;
  protected readonly isEntering = signal(false);
  protected readonly proposalViewerState = signal<ProposalViewerState | null>(null);
  protected readonly proposalViewerBusy = signal(false);
  protected readonly proposalRefreshBusy = signal(false);
  protected readonly galleryViewerState = signal<GalleryViewerState | null>(null);
  protected readonly galleryPrintState = signal<GalleryPrintState | null>(null);
  protected readonly artifactCatalogState = signal<ArtifactCatalogState | null>(null);
  protected readonly tabletSceneInitialAgentId = signal<string | null>(null);
  protected readonly mascotCommand = signal<MascotCommand | null>(null);
  protected readonly mascotMode = computed<MascotPersistentMode>(() => {
    if (
      this.workspace.activeChatBusy() ||
      this.proposalViewerBusy() ||
      this.proposalRefreshBusy()
    ) {
      return 'thinking';
    }
    if (this.ui.overlay()?.type === 'artifact-viewer' && this.proposalViewerState()) {
      return 'waiting';
    }
    const session = this.workspace.activeSession();
    if (!session || session.status === 'draft' || this.isProjectEmpty(session)) {
      return 'waiting';
    }
    return 'idle';
  });
  protected readonly mascotPaused = computed(
    () => this.ui.overlay() !== null || this.ui.toolPhase() !== 'idle',
  );
  protected readonly mascotMessage = computed(() => {
    const mode = this.mascotMode();
    if (mode === 'thinking') {
      return this.proposalRefreshBusy()
        ? '我正在重新整理这个方案…'
        : '我正在把你的想法折成清晰的方案…';
    }
    if (this.ui.overlay()?.type === 'artifact-viewer' && this.proposalViewerState()) {
      return '这个方案可以吗？确认后我们就开工。';
    }
    const session = this.workspace.activeSession();
    if (!session) {
      return '我准备好了，告诉我你想折什么。';
    }
    if (session.status === 'draft') {
      return '新项目准备好了，先告诉我想制作什么。';
    }
    return `已切换到「${session.title}」，我会继续整理这个项目。`;
  });
  private readonly referenceImagePicker = viewChild(ReferenceImagePickerComponent);
  private readonly appShell = viewChild(AppShellComponent);
  private readonly proposalViewerTemplate =
    viewChild<TemplateRef<unknown>>('proposalViewerTemplate');
  private readonly galleryViewerTemplate = viewChild<TemplateRef<unknown>>('galleryViewerTemplate');
  private readonly profileTemplate = viewChild<TemplateRef<unknown>>('profileTemplate');
  private readonly settingsTemplate = viewChild<TemplateRef<unknown>>('settingsTemplate');
  private readonly tabletSceneTemplate = viewChild<TemplateRef<unknown>>('tabletSceneTemplate');
  private readonly artifactCatalogTemplate = viewChild<TemplateRef<unknown>>('artifactCatalogTemplate');
  private readonly overlays = inject(OverlayService);
  private readonly browserActions = inject(BrowserActionsService);
  private readonly objectUrls = inject(ObjectUrlService);
  private readonly document = inject(DOCUMENT);
  private composerTextAfterViewerClose = '';
  private focusComposerAfterGalleryClose = false;
  private printAfterHandler: (() => void) | null = null;
  private userMenuTrigger: HTMLElement | null = null;
  private toastTimer: number | null = null;
  private pendingNoteUndo: PendingNoteUndo | null = null;
  private readonly sessionReferenceUrls = new Map<string, string>();
  private mascotCommandSequence = 0;
  private observedMascotConversationId: string | null = null;
  private readonly observedMascotMessageStatuses = new Map<string, string>();
  private readonly observeChatForMascot = effect(() => {
    const conversationId = this.workspace.activeSessionId();
    const messages = this.workspace.activeMessages();
    if (conversationId !== this.observedMascotConversationId) {
      this.observedMascotConversationId = conversationId;
      this.observedMascotMessageStatuses.clear();
      for (const message of messages) {
        if (message.role === 'assistant') {
          this.observedMascotMessageStatuses.set(message.id, message.status);
        }
      }
      return;
    }

    const presentIds = new Set<string>();
    for (const message of messages) {
      if (message.role !== 'assistant') {
        continue;
      }
      presentIds.add(message.id);
      const previous = this.observedMascotMessageStatuses.get(message.id);
      this.observedMascotMessageStatuses.set(message.id, message.status);
      if (!previous || previous === message.status) {
        continue;
      }
      if (message.status === 'complete') {
        this.issueMascotCommand('nod');
      } else if (message.status === 'error') {
        this.issueMascotCommand('bow', message.content);
      }
    }
    for (const id of this.observedMascotMessageStatuses.keys()) {
      if (!presentIds.has(id)) {
        this.observedMascotMessageStatuses.delete(id);
      }
    }
  });
  private readonly observeAssistantNavigation = effect(() => {
    const target = this.workspace.assistantNavigation();
    if (!target) return;
    queueMicrotask(() => {
      if (this.workspace.assistantNavigation() !== target) return;
      if (target === 'progress') {
        this.selectTool('tablet');
      } else {
        const active = this.document.activeElement;
        this.openArtifactCatalog(active instanceof HTMLElement ? active : this.document.body);
      }
      this.workspace.consumeAssistantNavigation();
    });
  });

  ngOnDestroy(): void {
    this.clearToastTimer();
    this.releaseSessionReferenceUrls();
  }

  protected async enterFromLanding(): Promise<void> {
    if (this.isEntering()) {
      return;
    }
    this.isEntering.set(true);
    this.ui.enterEmptyWorkspace();
    await Promise.all([this.workspace.loadCurrentUser(), this.workspace.loadDemoWorkspace()]);
    if (this.workspace.hasSessions()) {
      this.ui.loadDemoNotifications();
    }
    this.isEntering.set(false);
  }

  protected async startProject(): Promise<void> {
    if (this.workspace.hasSessions()) {
      const session = await this.workspace.createBlankSession();
      if (session) {
        this.ui.enterActiveWorkspace();
      } else {
        this.issueMascotCommand('bow', '新项目创建失败，请重试。');
      }
      return;
    }
    await this.loadDemoWorkspace();
  }

  protected async loadDemoWorkspace(): Promise<void> {
    if (this.workspace.isLoading()) {
      return;
    }
    await this.workspace.loadDemoWorkspace();
    if (this.workspace.hasSessions()) {
      this.ui.enterActiveWorkspace();
      this.ui.loadDemoNotifications();
    }
  }

  protected selectSession(sessionId: string): void {
    if (this.workspace.selectSession(sessionId)) {
      this.ui.enterActiveWorkspace();
    }
  }

  protected selectTool(tool: WorkspaceTool): void {
    this.ui.requestTool(tool);
    if (tool === 'gallery') {
      void this.workspace.refreshGallery();
    }
  }

  protected completeToolAnimation(event: AnimationEvent): void {
    if (event.target === event.currentTarget) {
      this.ui.completeToolAnimation();
    }
  }

  protected handlePrompt(prompt: string): void {
    const session = this.workspace.activeSession();
    if (!session) {
      void this.handleCreateProject(prompt);
      return;
    }
    this.workspace.sendChatMessage(session.id, prompt);
  }

  protected async handleCreateProject(request: ProjectCreationRequest | string): Promise<void> {
    const prompt = typeof request === 'string' ? request : request.prompt;
    const manufacturingRoute = typeof request === 'string' ? 'template' : request.manufacturingRoute;
    const includeCrossViewCartoon =
      typeof request === 'string' ? false : request.includeCrossViewCartoon;
    let session = this.workspace.activeSession();
    if (!session || session.backendRunId || session.status !== 'draft') {
      session = await this.workspace.createBlankSession();
    }
    if (!session) {
      this.showTransientToast('无法创建项目草稿，请重试。', 'error');
      return;
    }
    this.ui.enterActiveWorkspace();
    if (!this.workspace.sendChatMessage(
      session.id,
      prompt,
      manufacturingRoute,
      includeCrossViewCartoon,
    )) {
      this.showTransientToast('无法提交创建请求，请重试。', 'error');
    }
  }

  protected async handleRunDecision(action: 'approve' | 'rerun' | 'stop'): Promise<void> {
    const ok = await this.workspace.decide(action);
    this.showTransientToast(
      ok ? `运行操作已提交：${action}` : '运行操作提交失败。',
      ok ? 'success' : 'error',
    );
  }

  protected requestImage(trigger: HTMLElement): void {
    this.referenceImagePicker()?.requestFileSelection(trigger);
  }

  protected async attachReferenceImage(image: LocalReferenceImage): Promise<void> {
    let session = this.workspace.activeSession();
    if (!session || session.backendRunId || session.status !== 'draft') {
      session = await this.workspace.createBlankSession();
    }
    if (!session) {
      this.objectUrls.revoke(image.url);
      this.issueMascotCommand('bow', '参考图无法绑定到项目，请重试。');
      this.showTransientToast('参考图无法绑定到项目，请重试。', 'error');
      return;
    }

    const attached = this.workspace.attachReferenceImageAndAnalyze(
      session.id,
      {
        src: image.url,
        alt: `${image.fileName} 本地参考图`,
        source: 'upload',
        fileName: image.fileName,
      },
      image.file,
    );
    if (!attached) {
      this.objectUrls.revoke(image.url);
      this.issueMascotCommand('bow', 'AI 正在回复，请稍后再添加参考图。');
      this.showTransientToast('AI 正在回复，请稍后再添加参考图。', 'error');
      return;
    }

    const previousUrl = this.sessionReferenceUrls.get(session.id);
    if (previousUrl) {
      this.objectUrls.revoke(previousUrl);
    }
    this.sessionReferenceUrls.set(session.id, image.url);
    this.ui.enterActiveWorkspace();
    this.showTransientToast('参考图已就绪；填写目标后点击“创建项目并开始”。', 'success');
  }

  protected focusCurrentProject(): void {
    this.document.defaultView?.setTimeout(() => this.appShell()?.focusChatComposer(), 20);
  }

  protected isProjectEmpty(session: CreationSession): boolean {
    return session.status === 'draft' && !session.backendRunId;
  }

  protected openTabletScene(trigger: HTMLElement, initialAgentId: string | null = null): void {
    const template = this.tabletSceneTemplate();
    const session = this.workspace.activeSession();
    if (!template || !session) {
      return;
    }
    this.tabletSceneInitialAgentId.set(initialAgentId);
    this.ui.openOverlay({ type: 'tablet-scene', entityId: session.id });
    this.overlays.open({
      id: 'tablet-scene',
      ariaLabel: `${session.title} Agent 工坊全景`,
      template,
      trigger,
      size: 'fullscreen',
      onClosed: () => {
        this.tabletSceneInitialAgentId.set(null);
        this.ui.closeOverlay();
      },
    });
  }

  protected openTabletAgentScene(request: WorkshopAgentOpenRequest): void {
    this.openTabletScene(request.trigger, request.agentId);
  }

  protected closeTabletScene(): void {
    this.overlays.requestClose('close-button');
  }

  protected openArtifactCatalog(trigger: HTMLElement): void {
    const session = this.workspace.activeSession();
    const template = this.artifactCatalogTemplate();
    if (!session?.backendRunId || !template) return;
    this.artifactCatalogState.set({ runId: session.backendRunId, projectTitle: session.title });
    this.overlays.open({
      id: 'artifact-catalog',
      ariaLabel: `${session.title}全部产物`,
      template,
      trigger,
      size: 'fullscreen',
      onClosed: () => {
        this.artifactCatalogState.set(null);
        this.ui.closeOverlay();
      },
    });
    this.ui.openOverlay({ type: 'artifact-catalog', entityId: session.backendRunId });
  }

  protected closeArtifactCatalog(): void {
    this.overlays.requestClose('close-button');
  }

  protected openGalleryArtifact(request: GalleryArtifactOpenRequest): void {
    const artifact = this.workspace
      .artifacts()
      .find((candidate) => candidate.id === request.artifactId);
    const template = this.galleryViewerTemplate();
    if (!artifact?.isInteractive || !template) {
      return;
    }

    this.galleryViewerState.set({
      artifactId: artifact.id,
      mode: 'sync',
      data: createGalleryViewerData(artifact),
    });
    this.workspace.markArtifactRead(artifact.id);
    this.ui.openOverlay({
      type: 'artifact-viewer',
      context: 'gallery',
      mode: 'sync',
      entityId: artifact.id,
    });
    this.overlays.open({
      id: 'gallery-viewer',
      ariaLabel: `${artifact.title}作品详情`,
      template,
      trigger: request.trigger,
      size: 'wide',
      onClosed: () => this.finishGalleryViewerClose(artifact.id),
    });
  }

  protected changeGalleryViewerMode(mode: ArtifactViewerMode): void {
    this.galleryViewerState.update((state) => (state ? { ...state, mode } : state));
    this.ui.updateViewerMode(mode);
  }

  protected closeGalleryViewer(): void {
    this.overlays.requestClose('close-button');
  }

  protected printGalleryArtifact(target: ArtifactPreviewTarget): void {
    const viewer = this.galleryViewerState();
    const view = this.document.defaultView;
    if (!viewer || !view || typeof view.print !== 'function') {
      this.showTransientToast('当前浏览器无法打开打印界面。', 'error');
      return;
    }

    this.clearGalleryPrintSheet();
    this.galleryPrintState.set({
      artifactId: viewer.artifactId,
      target,
      title: `${viewer.data.title} · ${viewer.data.titleEn}`,
      label: target === 'model' ? '3D 模型预览' : '2D 展开图',
      image: target === 'model' ? viewer.data.modelImage : viewer.data.blueprintImage,
      imageAlt: target === 'model' ? viewer.data.modelAlt : viewer.data.blueprintAlt,
      summary: viewer.data.summary,
    });

    const clearAfterPrint = (): void => this.clearGalleryPrintSheet();
    this.printAfterHandler = clearAfterPrint;
    view.addEventListener('afterprint', clearAfterPrint, { once: true });
    view.requestAnimationFrame(() => {
      try {
        view.print();
      } catch {
        this.clearGalleryPrintSheet();
        this.showTransientToast('打印界面打开失败，请重试。', 'error');
      }
    });
  }

  protected async shareGalleryArtifact(): Promise<void> {
    const viewer = this.galleryViewerState();
    const url = this.document.defaultView?.location.href;
    if (!viewer || !url) {
      return;
    }
    const result = await this.browserActions.shareOrCopy({
      title: `Paperverse · ${viewer.data.title}`,
      text: viewer.data.summary,
      url,
    });
    if (result === 'shared') {
      this.showTransientToast('作品已通过系统分享。', 'success');
    } else if (result === 'copied') {
      this.showTransientToast('分享链接已复制。', 'success');
    } else {
      this.showTransientToast('当前浏览器无法分享或复制链接。', 'error');
    }
  }

  protected async remakeGalleryArtifact(): Promise<void> {
    if (!this.galleryViewerState()) {
      return;
    }
    const session = await this.workspace.createBlankSession();
    if (!session) {
      this.showTransientToast('新项目创建失败，请重试。', 'error');
      return;
    }
    this.focusComposerAfterGalleryClose = true;
    this.ui.enterActiveWorkspace();
    this.overlays.requestClose('action');
  }

  protected toggleUserMenu(trigger: HTMLElement): void {
    this.userMenuTrigger = trigger;
    this.ui.setDropdownOpen(!this.ui.dropdownOpen());
  }

  protected dismissUserMenu(reason: 'escape' | 'outside'): void {
    this.ui.setDropdownOpen(false);
    if (reason === 'escape') {
      this.userMenuTrigger?.focus({ preventScroll: true });
    }
  }

  protected handleUserMenuAction(action: UserMenuAction): void {
    this.ui.setDropdownOpen(false);
    if (action === 'profile') {
      this.openProfile();
    } else if (action === 'settings') {
      void this.openSettings();
    } else {
      this.logout();
    }
  }

  protected closeAccountOverlay(): void {
    this.overlays.requestClose('close-button');
  }

  protected updateSettingsDraft(patch: Parameters<SettingsStore['updateDraft']>[0]): void {
    this.settings.updateDraft(patch);
  }

  protected cancelSettings(): void {
    this.settings.discardDraft();
    this.overlays.requestClose('action');
  }

  protected async saveSettings(): Promise<void> {
    if (await this.settings.saveDraft()) {
      this.showTransientToast('设置已保存到此浏览器。', 'success');
      this.overlays.requestClose('action');
    }
  }

  protected showProfileEditFeedback(): void {
    this.showTransientToast('资料编辑将在账户服务接入后开放。', 'info');
  }

  protected showPasswordFeedback(): void {
    this.showTransientToast('修改密码将在账户服务接入后开放。', 'info');
  }

  protected showVoiceFeedback(): void {
    this.showTransientToast('语音输入将在识别服务接入后开放。', 'info');
  }

  protected dismissToast(toastId: string): void {
    this.clearToastTimer();
    if (this.pendingNoteUndo?.toastId === toastId) {
      this.pendingNoteUndo = null;
    }
    this.ui.dismissToast(toastId);
  }

  protected handleToastAction(toastId: string): void {
    const pending = this.pendingNoteUndo;
    if (!pending || pending.toastId !== toastId) {
      return;
    }
    this.clearToastTimer();
    this.pendingNoteUndo = null;
    this.workspace.restoreCustomNote(pending.sessionId, pending.note);
    this.ui.dismissToast(toastId);
  }

  protected openProposalViewer(request: ProposalOpenRequest): void {
    const session = this.workspace.activeSession();
    const template = this.proposalViewerTemplate();
    const proposal = session?.proposals.find((candidate) => candidate.id === request.proposalId);
    if (!session || !proposal || !template) {
      return;
    }

    this.workspace.selectProposal(session.id, proposal.id);
    const viewerState: ProposalViewerState = {
      sessionId: session.id,
      proposalId: proposal.id,
      mode: 'sync',
      data: createProposalViewerData(proposal),
    };
    this.proposalViewerState.set(viewerState);
    this.proposalViewerBusy.set(false);
    this.ui.openOverlay({
      type: 'artifact-viewer',
      context: 'proposal',
      mode: 'sync',
      entityId: proposal.id,
    });
    this.overlays.open({
      id: 'proposal-viewer',
      ariaLabel: `方案 ${proposal.label} 预览与结构确认`,
      template,
      trigger: request.trigger,
      size: 'wide',
      canClose: (reason) => reason === 'action' || !this.proposalViewerBusy(),
      onClosed: () => this.finishProposalViewerClose(session.id, proposal.id),
    });
  }

  protected changeProposalViewerMode(mode: ArtifactViewerMode): void {
    this.proposalViewerState.update((state) => (state ? { ...state, mode } : state));
    this.ui.updateViewerMode(mode);
  }

  protected closeProposalViewer(): void {
    this.overlays.requestClose('close-button');
  }

  protected continueProposalOptimization(): void {
    const state = this.proposalViewerState();
    if (!state || this.proposalViewerBusy()) {
      return;
    }
    this.composerTextAfterViewerClose = `继续优化${state.data.title}：`;
    this.overlays.requestClose('action');
  }

  protected async confirmProposal(): Promise<void> {
    const state = this.proposalViewerState();
    if (!state || this.proposalViewerBusy()) {
      return;
    }

    this.proposalViewerBusy.set(true);
    const result = await this.workspace.confirmProposal(state.sessionId, state.proposalId);
    if (!result) {
      this.proposalViewerBusy.set(false);
      this.issueMascotCommand('bow', '方案确认失败，请重试。');
      this.showTransientToast('方案确认失败，请重试。', 'error');
      return;
    }
    this.issueMascotCommand('cheer', '方案已确认，工坊开始协作。');
    if (result.hasStatusUpdate) {
      this.ui.flagWorkshopStatusUpdate();
    }
    this.overlays.requestClose('action');
  }

  protected async refreshProposal(proposalId: string): Promise<void> {
    const sessionId = this.workspace.activeSessionId();
    if (!sessionId || this.proposalRefreshBusy()) {
      return;
    }
    this.proposalRefreshBusy.set(true);
    const refreshed = await this.workspace.refreshProposal(sessionId, proposalId);
    this.proposalRefreshBusy.set(false);
    if (refreshed) {
      this.issueMascotCommand('nod');
    } else {
      this.issueMascotCommand('bow', '方案刷新失败，请重试。');
      this.showTransientToast('方案刷新失败，请重试。', 'error');
    }
  }

  protected editNote(action: StickyNoteEditAction): void {
    this.workspace.editNote(action.sessionId, action.noteId, action.content, action.title);
  }

  protected addNote(sessionId: string): void {
    if (!this.workspace.addCustomNote(sessionId)) {
      this.showNoteLimitFeedback();
    }
  }

  protected showNoteLimitFeedback(): void {
    this.showTransientToast('玻璃板最多放置 12 张便利贴。', 'info');
  }

  protected deleteNote(action: StickyNoteAction): void {
    const note = this.workspace.removeCustomNote(action.sessionId, action.noteId);
    if (!note) {
      return;
    }
    this.clearToastTimer();
    const toastId = this.ui.showToast({
      message: '已删除自定义便利贴。',
      tone: 'info',
      actionLabel: '撤销',
    });
    this.pendingNoteUndo = { toastId, sessionId: action.sessionId, note };
    this.toastTimer =
      this.document.defaultView?.setTimeout(() => {
        this.toastTimer = null;
        if (this.pendingNoteUndo?.toastId === toastId) {
          this.pendingNoteUndo = null;
        }
        this.ui.dismissToast(toastId);
      }, 5000) ?? null;
  }

  protected moveNote(action: StickyNoteMoveAction): void {
    this.workspace.moveNote(action.sessionId, action.noteId, action.position);
  }

  protected raiseNote(action: StickyNoteAction): void {
    this.workspace.bringNoteToFront(action.sessionId, action.noteId);
  }

  protected applyNoteSuggestion(action: StickyNoteAction): void {
    this.workspace.applyNoteSuggestion(action.sessionId, action.noteId);
  }

  protected keepNoteSuggestion(action: StickyNoteAction): void {
    this.workspace.keepManualNote(action.sessionId, action.noteId);
  }

  protected clearNoteHighlight(action: StickyNoteAction): void {
    this.workspace.clearNoteHighlight(action.sessionId, action.noteId);
  }

  private finishProposalViewerClose(sessionId: string, proposalId: string): void {
    const current = this.proposalViewerState();
    if (current?.sessionId === sessionId && current.proposalId === proposalId) {
      this.proposalViewerState.set(null);
      this.proposalViewerBusy.set(false);
      this.ui.closeOverlay();
    }

    const composerText = this.composerTextAfterViewerClose;
    this.composerTextAfterViewerClose = '';
    if (composerText) {
      this.document.defaultView?.setTimeout(() => {
        this.appShell()?.focusChatComposer(composerText);
      }, 20);
    }
  }

  private finishGalleryViewerClose(artifactId: string): void {
    this.clearGalleryPrintSheet();
    if (this.galleryViewerState()?.artifactId === artifactId) {
      this.galleryViewerState.set(null);
      this.ui.closeOverlay();
    }
    if (this.focusComposerAfterGalleryClose) {
      this.focusComposerAfterGalleryClose = false;
      this.document.defaultView?.setTimeout(() => this.appShell()?.focusChatComposer(), 20);
    }
  }

  private clearGalleryPrintSheet(): void {
    const view = this.document.defaultView;
    if (view && this.printAfterHandler) {
      view.removeEventListener('afterprint', this.printAfterHandler);
    }
    this.printAfterHandler = null;
    this.galleryPrintState.set(null);
  }

  private openProfile(): void {
    const template = this.profileTemplate();
    if (!template || !this.workspace.user()) {
      return;
    }
    this.ui.openOverlay({ type: 'profile' });
    this.overlays.open({
      id: 'profile-modal',
      ariaLabel: '个人中心',
      template,
      trigger: this.userMenuTrigger,
      size: 'account',
      onClosed: () => this.ui.closeOverlay(),
    });
  }

  private async openSettings(): Promise<void> {
    const template = this.settingsTemplate();
    if (!template) {
      return;
    }
    if (!this.settings.isLoaded()) {
      await this.settings.load();
    }
    this.settings.beginDraft();
    this.ui.openOverlay({ type: 'settings' });
    this.overlays.open({
      id: 'settings-modal',
      ariaLabel: '设置',
      template,
      trigger: this.userMenuTrigger,
      size: 'account',
      canClose: (reason) => reason === 'action' || !this.settings.isSaving(),
      onClosed: () => {
        this.settings.discardDraft();
        this.ui.closeOverlay();
      },
    });
  }

  private logout(): void {
    this.clearToastTimer();
    this.clearGalleryPrintSheet();
    this.overlays.forceClose('action');
    this.workspace.clearTransientSessions();
    this.releaseSessionReferenceUrls();
    this.settings.discardDraft();
    this.ui.returnToLanding();
    this.pendingNoteUndo = null;
    this.userMenuTrigger = null;
  }

  private showTransientToast(message: string, tone: 'success' | 'info' | 'error'): void {
    this.clearToastTimer();
    this.pendingNoteUndo = null;
    const toastId = this.ui.showToast({ message, tone });
    this.toastTimer =
      this.document.defaultView?.setTimeout(() => {
        this.toastTimer = null;
        this.ui.dismissToast(toastId);
      }, 2600) ?? null;
  }

  private issueMascotCommand(action: MascotGesture, message?: string): void {
    this.mascotCommandSequence += 1;
    this.mascotCommand.set({ id: this.mascotCommandSequence, action, message });
  }

  private clearToastTimer(): void {
    if (this.toastTimer !== null) {
      this.document.defaultView?.clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
  }

  private releaseSessionReferenceUrls(): void {
    for (const url of this.sessionReferenceUrls.values()) {
      this.objectUrls.revoke(url);
    }
    this.sessionReferenceUrls.clear();
  }
}
