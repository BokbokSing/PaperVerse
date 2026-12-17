import { Injectable, OnDestroy, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { finalize } from 'rxjs/operators';

import {
  Artifact,
  ChatMessage,
  CreationSession,
  GalleryDisplayItem,
  ManufacturingRoute,
  Point,
  ReferenceImage,
  StickyNote,
  StickyNoteColor,
  StructuredStickyNoteKind,
  StructuredNoteUpdate,
  UserProfile,
  WorkflowAdvanceResult,
} from '../models';
import {
  NotesPersistenceService,
  PersistedNotePatch,
} from '../persistence/notes-persistence.service';
import {
  ARTIFACT_REPOSITORY,
  CHAT_GATEWAY,
  SESSION_REPOSITORY,
  USER_REPOSITORY,
  WORKFLOW_GATEWAY,
} from '../ports';
import { ClockService } from '../utilities/clock.service';
import { RuntimeIdService } from '../utilities/runtime-id.service';

@Injectable({ providedIn: 'root' })
export class WorkspaceStore implements OnDestroy {
  private readonly sessionRepository = inject(SESSION_REPOSITORY);
  private readonly artifactRepository = inject(ARTIFACT_REPOSITORY);
  private readonly chatGateway = inject(CHAT_GATEWAY);
  private readonly userRepository = inject(USER_REPOSITORY);
  private readonly workflowGateway = inject(WORKFLOW_GATEWAY);
  private readonly notesPersistence = inject(NotesPersistenceService);
  private readonly clock = inject(ClockService);
  private readonly ids = inject(RuntimeIdService);

  private readonly sessionsState = signal<readonly CreationSession[]>([]);
  private readonly activeSessionIdState = signal<string | null>(null);
  private readonly artifactsState = signal<readonly Artifact[]>([]);
  private readonly displayItemsState = signal<readonly GalleryDisplayItem[]>([]);
  private readonly userState = signal<UserProfile | null>(null);
  private readonly loadingState = signal(false);
  private readonly errorState = signal<string | null>(null);
  private readonly busyChatSessionIdsState = signal<ReadonlySet<string>>(new Set());
  private readonly assistantNavigationState = signal<'progress' | 'artifacts' | null>(null);
  private readonly chatSubscriptions = new Map<string, Subscription>();
  private readonly pendingReferenceFiles = new Map<string, File>();
  private activeRefreshTimer: ReturnType<typeof setTimeout> | undefined;
  private activeRefreshGeneration = 0;
  private loadGeneration = 0;

  readonly sessions = this.sessionsState.asReadonly();
  readonly activeSessionId = this.activeSessionIdState.asReadonly();
  readonly artifacts = this.artifactsState.asReadonly();
  readonly displayItems = this.displayItemsState.asReadonly();
  readonly user = this.userState.asReadonly();
  readonly isLoading = this.loadingState.asReadonly();
  readonly error = this.errorState.asReadonly();
  readonly hasSessions = computed(() => this.sessionsState().length > 0);
  readonly activeSession = computed(() => {
    const activeId = this.activeSessionIdState();
    return this.sessionsState().find((session) => session.id === activeId) ?? null;
  });
  readonly activeMessages = computed(() => this.activeSession()?.messages ?? []);
  readonly activeNotes = computed(() => this.activeSession()?.notes ?? []);
  readonly activeProposals = computed(() => this.activeSession()?.proposals ?? []);
  readonly activeAgentTasks = computed(() => this.activeSession()?.agentTasks ?? []);
  readonly activeChatBusy = computed(() => {
    const sessionId = this.activeSessionIdState();
    return sessionId ? this.busyChatSessionIdsState().has(sessionId) : false;
  });
  readonly assistantNavigation = this.assistantNavigationState.asReadonly();

  ngOnDestroy(): void {
    this.cancelAllChatStreams();
    this.cancelActiveSessionRefresh();
  }

  async loadCurrentUser(): Promise<UserProfile | null> {
    const existing = this.userState();
    if (existing) {
      return existing;
    }
    try {
      const user = await this.userRepository.getCurrentUser();
      this.userState.set(user);
      return user;
    } catch {
      this.errorState.set('用户信息加载失败，请重试。');
      return null;
    }
  }

  async loadDemoWorkspace(): Promise<void> {
    if (this.sessionsState().length > 0) {
      return;
    }

    const generation = ++this.loadGeneration;
    const existingArtifacts = this.artifactsState();
    const existingDisplayItems = this.displayItemsState();
    const existingUser = this.userState();
    this.loadingState.set(true);
    this.errorState.set(null);
    try {
      const sessions = await this.sessionRepository.getDemoSessions();
      if (generation !== this.loadGeneration) {
        return;
      }

      const restoredSessions = sessions.map((session) => this.restorePersistedNotes(session));
      this.sessionsState.set(restoredSessions);
      this.activeSessionIdState.set(restoredSessions[0]?.id ?? null);
      if (restoredSessions[0]?.backendRunId) {
        this.scheduleActiveSessionRefresh(restoredSessions[0].id, 0);
      }
      this.loadingState.set(false);
      await this.loadSupplementalWorkspaceData(
        generation,
        existingArtifacts,
        existingDisplayItems,
        existingUser,
      );
    } catch {
      if (generation === this.loadGeneration) {
        this.errorState.set('演示工作区加载失败，请重试。');
      }
    } finally {
      if (generation === this.loadGeneration) {
        this.loadingState.set(false);
      }
    }
  }

  private async loadSupplementalWorkspaceData(
    generation: number,
    existingArtifacts: readonly Artifact[],
    existingDisplayItems: readonly GalleryDisplayItem[],
    existingUser: UserProfile | null,
  ): Promise<void> {
    const [artifacts, displayItems, user] = await Promise.allSettled([
      existingArtifacts.length > 0
        ? Promise.resolve(existingArtifacts)
        : this.artifactRepository.listArtifacts(),
      existingDisplayItems.length > 0
        ? Promise.resolve(existingDisplayItems)
        : this.artifactRepository.listDisplayItems(),
      existingUser ? Promise.resolve(existingUser) : this.userRepository.getCurrentUser(),
    ]);
    if (generation !== this.loadGeneration) return;
    if (artifacts.status === 'fulfilled') this.artifactsState.set(artifacts.value);
    if (displayItems.status === 'fulfilled') this.displayItemsState.set(displayItems.value);
    if (user.status === 'fulfilled') this.userState.set(user.value);
  }

  async refreshGallery(): Promise<boolean> {
    try {
      const artifacts = await this.artifactRepository.refreshArtifacts();
      this.artifactsState.set(artifacts);
      return true;
    } catch {
      this.errorState.set('作品纸箱刷新失败，请稍后重试。');
      return false;
    }
  }

  async createBlankSession(): Promise<CreationSession | null> {
    try {
      const session = await this.sessionRepository.createBlankSession();
      this.sessionsState.update((sessions) => [session, ...sessions]);
      this.activeSessionIdState.set(session.id);
      return session;
    } catch {
      this.errorState.set('无法创建新会话，请重试。');
      return null;
    }
  }

  selectSession(sessionId: string): boolean {
    if (!this.sessionsState().some((session) => session.id === sessionId)) {
      return false;
    }
    this.activeSessionIdState.set(sessionId);
    const session = this.getSession(sessionId);
    if (session?.backendRunId) {
      this.scheduleActiveSessionRefresh(session.id, 0);
    } else {
      this.cancelActiveSessionRefresh();
    }
    return true;
  }

  clearTransientSessions(): void {
    this.cancelAllChatStreams();
    this.cancelActiveSessionRefresh();
    this.loadGeneration += 1;
    this.sessionsState.set([]);
    this.activeSessionIdState.set(null);
    this.loadingState.set(false);
    this.errorState.set(null);
  }

  sendChatMessage(
    sessionId: string,
    rawText: string,
    manufacturingRoute: ManufacturingRoute = 'template',
    includeCrossViewCartoon = false,
  ): boolean {
    const text = rawText.trim();
    const session = this.getSession(sessionId);
    if (!text || !session || this.isChatBusy(sessionId)) {
      return false;
    }

    const now = this.clock.nowIso();
    const userMessageId = this.ids.next(`message-${sessionId}-user`);
    const assistantMessageId = this.ids.next(`message-${sessionId}-assistant`);
    this.appendMessage(sessionId, {
      id: userMessageId,
      role: 'user',
      content: text,
      status: 'complete',
      createdAt: now,
    });
    this.appendMessage(sessionId, {
      id: assistantMessageId,
      role: 'assistant',
      content: '正在整理需求',
      status: 'thinking',
      createdAt: now,
    });
    this.setChatBusy(sessionId, true);

    let streamedContent = '';
    let replyCompleted = false;
    let queuedUpdates: readonly StructuredNoteUpdate[] = [];

    try {
      const subscription = this.chatGateway
        .send({
          sessionId,
          runId: session.backendRunId,
          messageId: userMessageId,
          text,
          file: this.pendingReferenceFiles.get(sessionId),
          manufacturingRoute,
          includeCrossViewCartoon,
        })
        .pipe(
          finalize(() => {
            this.chatSubscriptions.delete(sessionId);
            this.setChatBusy(sessionId, false);
          }),
        )
        .subscribe({
          next: (event) => {
            switch (event.type) {
              case 'thinking':
                this.updateMessage(sessionId, assistantMessageId, {
                  content: event.label,
                  status: 'thinking',
                });
                break;
              case 'token':
                streamedContent += event.token;
                this.updateMessage(sessionId, assistantMessageId, {
                  content: streamedContent,
                  status: 'streaming',
                });
                break;
              case 'completed':
                replyCompleted = true;
                this.updateMessage(sessionId, assistantMessageId, {
                  content: event.message,
                  status: 'complete',
                });
                if (queuedUpdates.length > 0) {
                  this.applyStructuredNoteUpdates(sessionId, queuedUpdates, assistantMessageId);
                  queuedUpdates = [];
                }
                break;
              case 'session-update':
                this.pendingReferenceFiles.delete(sessionId);
                this.updateSession(sessionId, (current) => ({
                  ...event.session,
                  id: current.id,
                  messages: current.messages,
                  referenceImage: current.referenceImage,
                  notes: current.notes,
                }));
                if (
                  event.session.backendRunId &&
                  this.activeSessionIdState() === sessionId &&
                  !isTerminalBackendStatus(event.session.backendStatus)
                ) {
                  this.scheduleActiveSessionRefresh(sessionId, 0);
                }
                break;
              case 'navigation':
                this.assistantNavigationState.set(event.target);
                break;
              case 'structured-summary': {
                const updates = event.updates.flatMap((update): readonly StructuredNoteUpdate[] =>
                  isStickyNoteKind(update.noteKind)
                    ? [
                        {
                          kind: update.noteKind,
                          content: update.content,
                          reason: update.reason,
                        },
                      ]
                    : [],
                );
                if (replyCompleted) {
                  this.applyStructuredNoteUpdates(sessionId, updates, assistantMessageId);
                } else {
                  queuedUpdates = updates;
                }
                break;
              }
              case 'error':
                this.updateMessage(sessionId, assistantMessageId, {
                  content: event.message,
                  status: 'error',
                });
                break;
            }
          },
          error: () => {
            this.updateMessage(sessionId, assistantMessageId, {
              content: '回复中断，请重试。',
              status: 'error',
            });
          },
          complete: () => {
            if (!replyCompleted) {
              const pending = this.getSession(sessionId)?.messages.find(
                (message) => message.id === assistantMessageId,
              );
              if (pending?.status === 'thinking' || pending?.status === 'streaming') {
                this.updateMessage(sessionId, assistantMessageId, {
                  content: '回复中断，请重试。',
                  status: 'error',
                });
              }
            }
          },
        });
      if (!subscription.closed) {
        this.chatSubscriptions.set(sessionId, subscription);
      }
      return true;
    } catch {
      this.updateMessage(sessionId, assistantMessageId, {
        content: '暂时无法开始回复，请重试。',
        status: 'error',
      });
      this.setChatBusy(sessionId, false);
      return false;
    }
  }

  consumeAssistantNavigation(): void {
    this.assistantNavigationState.set(null);
  }

  attachReferenceImageAndAnalyze(sessionId: string, image: ReferenceImage, file?: File): boolean {
    if (!this.getSession(sessionId) || this.isChatBusy(sessionId)) {
      return false;
    }

    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      referenceImage: image,
      updatedAt: this.clock.nowIso(),
    }));
    if (!updated) {
      return false;
    }
    if (file) {
      this.pendingReferenceFiles.set(sessionId, file);
    }
    return true;
  }

  appendMessage(sessionId: string, message: ChatMessage): boolean {
    return this.updateSession(sessionId, (session) => ({
      ...session,
      messages: [...session.messages, message],
      updatedAt: this.clock.nowIso(),
    }));
  }

  updateMessage(
    sessionId: string,
    messageId: string,
    patch: Partial<Pick<ChatMessage, 'content' | 'status' | 'durationLabel'>>,
  ): boolean {
    if (!this.getSession(sessionId)?.messages.some((message) => message.id === messageId)) {
      return false;
    }
    return this.updateSession(sessionId, (session) => ({
      ...session,
      messages: session.messages.map((message) =>
        message.id === messageId ? { ...message, ...patch } : message,
      ),
      updatedAt: this.clock.nowIso(),
    }));
  }

  editNote(sessionId: string, noteId: string, content: string, title?: string): boolean {
    if (!this.hasNote(sessionId, noteId)) {
      return false;
    }
    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) =>
        note.id === noteId
          ? {
              ...note,
              title: note.kind === 'custom' && title !== undefined ? title : note.title,
              content,
              source: 'user' as const,
              suggestedContent: undefined,
              lastUpdatedAt: this.clock.nowIso(),
            }
          : note,
      ),
      updatedAt: this.clock.nowIso(),
    }));
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  addCustomNote(sessionId: string): StickyNote | null {
    const session = this.getSession(sessionId);
    if (!session || session.notes.length >= MAX_NOTES_PER_SESSION) {
      return null;
    }

    const customIndex = session.notes.filter((note) => note.kind === 'custom').length;
    let id: string;
    do {
      id = this.ids.next(`note-${sessionId}-custom`);
    } while (session.notes.some((note) => note.id === id));

    const now = this.clock.nowIso();
    const note: StickyNote = {
      id,
      kind: 'custom',
      title: '',
      content: '',
      color: CUSTOM_NOTE_COLORS[customIndex % CUSTOM_NOTE_COLORS.length],
      position: CUSTOM_NOTE_POSITIONS[customIndex % CUSTOM_NOTE_POSITIONS.length],
      zIndex: Math.max(0, ...session.notes.map((candidate) => candidate.zIndex)) + 1,
      source: 'user',
      lastUpdatedAt: now,
    };
    const updated = this.updateSession(sessionId, (current) => ({
      ...current,
      notes: [...current.notes, note],
      updatedAt: now,
    }));
    if (!updated) {
      return null;
    }
    this.persistSessionNotes(sessionId);
    return note;
  }

  removeCustomNote(sessionId: string, noteId: string): StickyNote | null {
    const note = this.getSession(sessionId)?.notes.find((candidate) => candidate.id === noteId);
    if (!note || note.kind !== 'custom') {
      return null;
    }
    const now = this.clock.nowIso();
    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.filter((candidate) => candidate.id !== noteId),
      updatedAt: now,
    }));
    if (!updated) {
      return null;
    }
    this.persistSessionNotes(sessionId);
    return note;
  }

  restoreCustomNote(sessionId: string, note: StickyNote): boolean {
    const session = this.getSession(sessionId);
    if (
      note.kind !== 'custom' ||
      !session ||
      session.notes.length >= MAX_NOTES_PER_SESSION ||
      session.notes.some((candidate) => candidate.id === note.id)
    ) {
      return false;
    }
    const updated = this.updateSession(sessionId, (current) => ({
      ...current,
      notes: [...current.notes, note],
      updatedAt: this.clock.nowIso(),
    }));
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  moveNote(sessionId: string, noteId: string, position: Point): boolean {
    if (
      !this.hasNote(sessionId, noteId) ||
      !Number.isFinite(position.x) ||
      !Number.isFinite(position.y)
    ) {
      return false;
    }
    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) =>
        note.id === noteId ? { ...note, position: { ...position } } : note,
      ),
    }));
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  bringNoteToFront(sessionId: string, noteId: string): boolean {
    if (!this.hasNote(sessionId, noteId)) {
      return false;
    }
    const updated = this.updateSession(sessionId, (session) => {
      const nextZIndex = Math.max(0, ...session.notes.map((note) => note.zIndex)) + 1;
      return {
        ...session,
        notes: session.notes.map((note) =>
          note.id === noteId ? { ...note, zIndex: nextZIndex } : note,
        ),
      };
    });
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  applyStructuredNoteUpdates(
    sessionId: string,
    updates: readonly StructuredNoteUpdate[],
    sourceMessageId?: string,
  ): boolean {
    const session = this.getSession(sessionId);
    const updateKinds = new Set(updates.map((update) => update.kind));
    if (
      updates.length === 0 ||
      !session?.notes.some((note) => note.kind !== 'custom' && updateKinds.has(note.kind))
    ) {
      return false;
    }
    const updateByKind = new Map(updates.map((update) => [update.kind, update]));
    const now = this.clock.nowIso();
    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) => {
        if (note.kind === 'custom') {
          return note;
        }
        const noteUpdate = updateByKind.get(note.kind);
        if (!noteUpdate) {
          return note;
        }
        if (note.source === 'user') {
          return {
            ...note,
            suggestedContent: {
              content: noteUpdate.content,
              reason: noteUpdate.reason,
              generatedAt: now,
              sourceMessageId,
            },
            highlightedAt: now,
          };
        }
        return {
          ...note,
          content: noteUpdate.content,
          source: 'ai' as const,
          lastUpdatedAt: now,
          highlightedAt: now,
        };
      }),
      updatedAt: now,
    }));
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  applyNoteSuggestion(sessionId: string, noteId: string): boolean {
    if (!this.hasNote(sessionId, noteId, (note) => note.suggestedContent !== undefined)) {
      return false;
    }
    const updated = this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) =>
        note.id === noteId && note.suggestedContent
          ? {
              ...note,
              content: note.suggestedContent.content,
              source: 'user' as const,
              lastUpdatedAt: this.clock.nowIso(),
              suggestedContent: undefined,
            }
          : note,
      ),
    }));
    if (updated) {
      this.persistSessionNotes(sessionId);
    }
    return updated;
  }

  keepManualNote(sessionId: string, noteId: string): boolean {
    if (!this.hasNote(sessionId, noteId, (note) => note.suggestedContent !== undefined)) {
      return false;
    }
    return this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) =>
        note.id === noteId ? { ...note, suggestedContent: undefined } : note,
      ),
    }));
  }

  clearNoteHighlight(sessionId: string, noteId: string): boolean {
    if (!this.hasNote(sessionId, noteId, (note) => note.highlightedAt !== undefined)) {
      return false;
    }
    return this.updateSession(sessionId, (session) => ({
      ...session,
      notes: session.notes.map((note) =>
        note.id === noteId ? { ...note, highlightedAt: undefined } : note,
      ),
    }));
  }

  selectProposal(sessionId: string, proposalId: string): boolean {
    if (!this.getSession(sessionId)?.proposals.some((proposal) => proposal.id === proposalId)) {
      return false;
    }
    return this.updateSession(sessionId, (session) => ({
      ...session,
      selectedProposalId: proposalId,
      updatedAt: this.clock.nowIso(),
    }));
  }

  async refreshProposal(sessionId: string, proposalId: string): Promise<boolean> {
    const proposal = this.getSession(sessionId)?.proposals.find(
      (candidate) => candidate.id === proposalId,
    );
    if (!proposal) {
      return false;
    }
    try {
      const refreshed = await this.workflowGateway.refreshProposal(proposal);
      return this.updateSession(sessionId, (session) => ({
        ...session,
        proposals: session.proposals.map((candidate) =>
          candidate.id === proposalId ? refreshed : candidate,
        ),
        updatedAt: this.clock.nowIso(),
      }));
    } catch {
      this.errorState.set('方案刷新失败，请重试。');
      return false;
    }
  }

  async confirmProposal(
    sessionId: string,
    proposalId: string,
  ): Promise<WorkflowAdvanceResult | null> {
    const session = this.sessionsState().find((candidate) => candidate.id === sessionId);
    if (!session || !session.proposals.some((proposal) => proposal.id === proposalId)) {
      return null;
    }

    try {
      const result = await this.workflowGateway.confirmProposal(session, proposalId);
      const now = this.clock.nowIso();
      this.updateSession(sessionId, (current) => ({
        ...current,
        status: result.sessionStatus,
        stage: result.stage,
        selectedProposalId: proposalId,
        finalProposalId: proposalId,
        agentTasks: result.agentTasks,
        messages: [
          ...current.messages,
          {
            id: this.ids.next(`message-${sessionId}-workflow`),
            role: 'assistant',
            content: result.assistantMessage,
            status: 'complete',
            createdAt: now,
          },
        ],
        updatedAt: now,
      }));
      return result;
    } catch {
      this.errorState.set('方案确认失败，请重试。');
      return null;
    }
  }

  async decide(action: 'approve' | 'rerun' | 'stop'): Promise<boolean> {
    const session = this.activeSession();
    if (!session?.backendRunId) {
      return false;
    }
    try {
      const updated = await this.workflowGateway.decide(session, action);
      const applied = this.updateSession(session.id, (current) => ({
        ...updated,
        id: current.id,
        messages: current.messages,
        notes: current.notes,
        referenceImage: current.referenceImage,
      }));
      if (applied) {
        if (isTerminalBackendStatus(updated.backendStatus)) {
          await this.refreshGallery();
        } else {
          this.scheduleActiveSessionRefresh(session.id, 0);
        }
      }
      return applied;
    } catch (error) {
      this.errorState.set(
        error instanceof Error ? error.message : '运行操作失败，请检查服务状态后重试。',
      );
      return false;
    }
  }

  markArtifactRead(artifactId: string): boolean {
    let found = false;
    this.artifactsState.update((artifacts) =>
      artifacts.map((artifact) => {
        if (artifact.id !== artifactId) {
          return artifact;
        }
        found = true;
        return { ...artifact, isUnread: false };
      }),
    );
    return found;
  }

  private updateSession(
    sessionId: string,
    updater: (session: CreationSession) => CreationSession,
  ): boolean {
    let found = false;
    this.sessionsState.update((sessions) =>
      sessions.map((session) => {
        if (session.id !== sessionId) {
          return session;
        }
        found = true;
        return updater(session);
      }),
    );
    return found;
  }

  private getSession(sessionId: string): CreationSession | undefined {
    return this.sessionsState().find((session) => session.id === sessionId);
  }

  private scheduleActiveSessionRefresh(sessionId: string, delayMs = 5000): void {
    this.cancelActiveSessionRefresh();
    const generation = this.activeRefreshGeneration;
    this.activeRefreshTimer = setTimeout(
      () => void this.refreshActiveSession(sessionId, generation),
      delayMs,
    );
  }

  private cancelActiveSessionRefresh(): void {
    this.activeRefreshGeneration += 1;
    if (this.activeRefreshTimer) clearTimeout(this.activeRefreshTimer);
    this.activeRefreshTimer = undefined;
  }

  private async refreshActiveSession(sessionId: string, generation: number): Promise<void> {
    const session = this.getSession(sessionId);
    if (
      generation !== this.activeRefreshGeneration ||
      this.activeSessionIdState() !== sessionId ||
      !session?.backendRunId
    ) {
      return;
    }
    try {
      const refreshed = await this.workflowGateway.refreshSession(session);
      if (generation !== this.activeRefreshGeneration) return;
      this.updateSession(sessionId, (current) => ({
        ...refreshed,
        id: current.id,
        messages: current.messages,
        notes: current.notes,
        referenceImage: current.referenceImage,
      }));
      if (!isTerminalBackendStatus(refreshed.backendStatus)) {
        this.activeRefreshTimer = setTimeout(
          () => void this.refreshActiveSession(sessionId, generation),
          5000,
        );
      } else if (!isTerminalBackendStatus(session.backendStatus)) {
        await this.refreshGallery();
      }
    } catch {
      if (generation === this.activeRefreshGeneration) {
        this.activeRefreshTimer = setTimeout(
          () => void this.refreshActiveSession(sessionId, generation),
          10_000,
        );
      }
    }
  }

  private hasNote(
    sessionId: string,
    noteId: string,
    predicate: (note: CreationSession['notes'][number]) => boolean = () => true,
  ): boolean {
    return (
      this.getSession(sessionId)?.notes.some((note) => note.id === noteId && predicate(note)) ??
      false
    );
  }

  private persistSessionNotes(sessionId: string): void {
    const session = this.sessionsState().find((candidate) => candidate.id === sessionId);
    if (session) {
      this.notesPersistence.save(session.id, session.notes);
    }
  }

  private restorePersistedNotes(session: CreationSession): CreationSession {
    const persisted = this.notesPersistence.load(session.id);
    const patches = new Map(persisted.map((patch) => [patch.id, patch] as const));
    const existingIds = new Set(session.notes.map((note) => note.id));
    const customNotes = persisted
      .flatMap((patch) => (patch.customNote ? [patch.customNote] : []))
      .filter((note) => !existingIds.has(note.id))
      .slice(0, Math.max(0, MAX_NOTES_PER_SESSION - session.notes.length));
    return {
      ...session,
      notes: [
        ...session.notes.map((note) => mergePersistedNote(note, patches.get(note.id))),
        ...customNotes,
      ],
    };
  }

  private isChatBusy(sessionId: string): boolean {
    return this.busyChatSessionIdsState().has(sessionId);
  }

  private setChatBusy(sessionId: string, busy: boolean): void {
    this.busyChatSessionIdsState.update((sessionIds) => {
      const next = new Set(sessionIds);
      if (busy) {
        next.add(sessionId);
      } else {
        next.delete(sessionId);
      }
      return next;
    });
  }

  private cancelAllChatStreams(): void {
    for (const subscription of this.chatSubscriptions.values()) {
      subscription.unsubscribe();
    }
    this.chatSubscriptions.clear();
    this.busyChatSessionIdsState.set(new Set());
    this.pendingReferenceFiles.clear();
  }
}

const MAX_NOTES_PER_SESSION = 12;
const CUSTOM_NOTE_COLORS: readonly StickyNoteColor[] = ['pink', 'mint', 'yellow', 'blue', 'lilac'];
const CUSTOM_NOTE_POSITIONS: readonly Point[] = [
  { x: 96, y: 96 },
  { x: 310, y: 96 },
  { x: 96, y: 248 },
  { x: 310, y: 248 },
  { x: 202, y: 156 },
  { x: 226, y: 180 },
];

const STICKY_NOTE_KINDS: readonly StructuredStickyNoteKind[] = [
  'goal',
  'summary',
  'material',
  'structure',
  'simplification',
  'steps',
];

function isStickyNoteKind(value: string): value is StructuredStickyNoteKind {
  return STICKY_NOTE_KINDS.some((kind) => kind === value);
}

function isTerminalBackendStatus(status: string | undefined): boolean {
  return new Set([
    'completed',
    'failed',
    'cancelled',
    'awaiting_approval',
    'awaiting_human_review',
  ]).has(status ?? '');
}

function mergePersistedNote(
  note: CreationSession['notes'][number],
  patch: PersistedNotePatch | undefined,
): CreationSession['notes'][number] {
  if (!patch) {
    return note;
  }
  return {
    ...note,
    position: patch.position,
    zIndex: patch.zIndex,
    ...(patch.userContent
      ? {
          content: patch.userContent.content,
          source: 'user' as const,
          lastUpdatedAt: patch.userContent.lastUpdatedAt,
        }
      : {}),
  };
}
