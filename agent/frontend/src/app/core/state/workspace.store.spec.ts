import { TestBed } from '@angular/core/testing';
import { Subject } from 'rxjs';

import { provideMockAdapters } from '../adapters/mock/mock-adapter.providers';
import { ChatStreamEvent } from '../models';
import { BROWSER_STORAGE } from '../persistence/storage.tokens';
import { ARTIFACT_REPOSITORY, CHAT_GATEWAY, ChatGateway } from '../ports';
import { MemoryStorage } from '../testing/memory-storage';
import { ClockService } from '../utilities/clock.service';
import { WorkspaceStore } from './workspace.store';

const TEST_NOW = '2026-07-19T01:02:03.000Z';

function configureWorkspaceStore(
  storage: Storage = new MemoryStorage(),
  chatGateway?: ChatGateway,
): WorkspaceStore {
  TestBed.configureTestingModule({
    providers: [
      provideMockAdapters(),
      { provide: BROWSER_STORAGE, useValue: storage },
      { provide: ClockService, useValue: { nowIso: () => TEST_NOW } },
      ...(chatGateway ? [{ provide: CHAT_GATEWAY, useValue: chatGateway }] : []),
    ],
  });
  return TestBed.inject(WorkspaceStore);
}

describe('WorkspaceStore', () => {
  it('loads the user identity without creating any session', async () => {
    const store = configureWorkspaceStore();
    await store.loadCurrentUser();

    expect(store.user()).toMatchObject({ username: 'fiberball', artifactCount: 4 });
    expect(store.sessions()).toEqual([]);
    expect(store.activeSession()).toBeNull();
  });

  it('loads three sessions and switches the complete context without cross-session mutation', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();

    expect(store.sessions()).toHaveLength(3);
    expect(store.activeSession()?.id).toBe('session-apple-active');
    const appleGoal = store.activeNotes().find((note) => note.kind === 'goal')!.content;

    expect(store.selectSession('session-hamster-keepsake')).toBe(true);
    expect(store.activeSession()?.title).toBe('仓鼠纸模制作');
    expect(store.activeMessages()[0].content).toContain('仓鼠');
    const hamsterGoalId = store.activeNotes().find((note) => note.kind === 'goal')!.id;
    expect(store.editNote('session-hamster-keepsake', hamsterGoalId, '仓鼠的用户版本')).toBe(true);

    store.selectSession('session-apple-active');
    expect(store.activeNotes().find((note) => note.kind === 'goal')!.content).toBe(appleGoal);
    expect(store.activeSession()?.finalProposalId).toBeNull();
    expect(store.artifacts()).toHaveLength(4);
  });

  it('keeps creation records when supplemental artifact loading fails', async () => {
    TestBed.configureTestingModule({
      providers: [
        provideMockAdapters(),
        { provide: BROWSER_STORAGE, useValue: new MemoryStorage() },
        { provide: ClockService, useValue: { nowIso: () => TEST_NOW } },
        {
          provide: ARTIFACT_REPOSITORY,
          useValue: {
            listArtifacts: vi.fn().mockRejectedValue(new Error('manifest unavailable')),
            refreshArtifacts: vi.fn().mockRejectedValue(new Error('manifest unavailable')),
            listDisplayItems: vi.fn().mockRejectedValue(new Error('manifest unavailable')),
            getArtifact: vi.fn().mockResolvedValue(null),
          },
        },
      ],
    });
    const store = TestBed.inject(WorkspaceStore);

    await store.loadDemoWorkspace();
    await Promise.resolve();

    expect(store.sessions()).toHaveLength(3);
    expect(store.activeSession()?.id).toBe('session-apple-active');
    expect(store.error()).toBeNull();
  });

  it('refreshes the gallery instead of keeping the initial artifact snapshot forever', async () => {
    const refreshArtifacts = vi.fn().mockResolvedValue([
      {
        id: 'run_new_house',
        title: 'A 字形建筑纸模',
        titleEn: 'run_new_house',
        status: 'complete',
        thumbnail: '/house.png',
        modelImage: '/house.png',
        blueprintImage: '/house.png',
        modelDownload: '/house.glb',
        blueprintDownload: '/house.pdf',
        difficulty: 3,
        estimatedMinutes: 120,
        completedAt: TEST_NOW,
        description: '制作状态：已完成',
        summary: '建筑纸模最终文件',
        materials: [],
        manufacturability: 100,
        manufacturabilityLabel: '质量门通过',
        partMap: { defaultPartId: 'whole', parts: [] },
        galleryPlacement: { x: 8, y: 8, width: 20, rotation: 0, layer: 0 },
        isInteractive: true,
        isUnread: false,
      },
    ]);
    TestBed.configureTestingModule({
      providers: [
        provideMockAdapters(),
        { provide: BROWSER_STORAGE, useValue: new MemoryStorage() },
        { provide: ClockService, useValue: { nowIso: () => TEST_NOW } },
        {
          provide: ARTIFACT_REPOSITORY,
          useValue: {
            listArtifacts: vi.fn().mockResolvedValue([]),
            refreshArtifacts,
            listDisplayItems: vi.fn().mockResolvedValue([]),
            getArtifact: vi.fn().mockResolvedValue(null),
          },
        },
      ],
    });
    const store = TestBed.inject(WorkspaceStore);
    await store.loadDemoWorkspace();

    expect(store.artifacts()).toEqual([]);
    expect(await store.refreshGallery()).toBe(true);
    expect(store.artifacts()[0]).toMatchObject({
      id: 'run_new_house',
      title: 'A 字形建筑纸模',
    });
    expect(refreshArtifacts).toHaveBeenCalledTimes(1);
  });

  it('protects user-edited notes by creating an explicit AI suggestion', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();
    const goal = store.activeNotes().find((note) => note.kind === 'goal')!;

    store.editNote('session-apple-active', goal.id, '这是我的苹果目标');
    store.applyStructuredNoteUpdates(
      'session-apple-active',
      [{ kind: 'goal', content: 'AI 的新目标', reason: '新聊天要求' }],
      'message-new',
    );

    const protectedNote = store.activeNotes().find((note) => note.id === goal.id)!;
    expect(protectedNote.content).toBe('这是我的苹果目标');
    expect(protectedNote.suggestedContent).toMatchObject({
      content: 'AI 的新目标',
      sourceMessageId: 'message-new',
    });

    expect(store.applyNoteSuggestion('session-apple-active', goal.id)).toBe(true);
    expect(store.activeNotes().find((note) => note.id === goal.id)).toMatchObject({
      content: 'AI 的新目标',
      source: 'user',
      suggestedContent: undefined,
    });
  });

  it('streams one chat turn and only applies structured notes after completion', async () => {
    const events = new Subject<ChatStreamEvent>();
    const gateway: ChatGateway = { send: vi.fn(() => events.asObservable()) };
    const store = configureWorkspaceStore(new MemoryStorage(), gateway);
    await store.loadDemoWorkspace();
    const sessionId = store.activeSessionId()!;
    const original = store.activeNotes().find((note) => note.kind === 'material')!.content;

    expect(store.sendChatMessage(sessionId, '  材料换成更厚的纸  ')).toBe(true);
    expect(store.activeChatBusy()).toBe(true);
    expect(store.activeMessages().at(-2)).toMatchObject({
      role: 'user',
      content: '材料换成更厚的纸',
    });
    expect(store.activeMessages().at(-1)).toMatchObject({
      role: 'assistant',
      status: 'thinking',
    });
    expect(store.sendChatMessage(sessionId, '连续发送')).toBe(false);

    events.next({ type: 'token', token: '已记录' });
    expect(store.activeMessages().at(-1)).toMatchObject({
      content: '已记录',
      status: 'streaming',
    });
    expect(store.activeNotes().find((note) => note.kind === 'material')!.content).toBe(original);

    events.next({ type: 'completed', message: '已记录更厚的纸张材料。' });
    expect(store.activeMessages().at(-1)?.status).toBe('complete');
    expect(store.activeNotes().find((note) => note.kind === 'material')!.content).toBe(original);

    events.next({
      type: 'structured-summary',
      updates: [
        {
          noteKind: 'material',
          content: '220g 白卡纸，适合加强支撑。',
          reason: '用户调整材料',
        },
      ],
    });
    expect(store.activeNotes().find((note) => note.kind === 'material')).toMatchObject({
      content: '220g 白卡纸，适合加强支撑。',
      source: 'ai',
      highlightedAt: TEST_NOW,
    });
    events.complete();
    expect(store.activeChatBusy()).toBe(false);
  });

  it('binds an uploaded reference image without creating a Run until submit', async () => {
    const events = new Subject<ChatStreamEvent>();
    const gateway: ChatGateway = { send: vi.fn(() => events.asObservable()) };
    const store = configureWorkspaceStore(new MemoryStorage(), gateway);
    await store.loadDemoWorkspace();
    const sessionId = store.activeSessionId()!;

    expect(
      store.attachReferenceImageAndAnalyze(sessionId, {
        src: 'blob:apple-reference',
        alt: 'apple.png 本地参考图',
        source: 'upload',
        fileName: 'apple.png',
      }),
    ).toBe(true);

    expect(store.activeSession()?.referenceImage).toMatchObject({
      src: 'blob:apple-reference',
      source: 'upload',
      fileName: 'apple.png',
    });
    expect(store.activeChatBusy()).toBe(false);
    expect(gateway.send).not.toHaveBeenCalled();
  });

  it('keeps a manual note and exposes an explicit AI update action after chat', async () => {
    const events = new Subject<ChatStreamEvent>();
    const gateway: ChatGateway = { send: () => events.asObservable() };
    const store = configureWorkspaceStore(new MemoryStorage(), gateway);
    await store.loadDemoWorkspace();
    const sessionId = store.activeSessionId()!;
    const goal = store.activeNotes().find((note) => note.kind === 'goal')!;
    store.editNote(sessionId, goal.id, '我手动确认的苹果目标');

    store.sendChatMessage(sessionId, '目标改成桌面摆件');
    events.next({ type: 'completed', message: '已整理新目标。' });
    events.next({
      type: 'structured-summary',
      updates: [
        {
          noteKind: 'goal',
          content: '制作一个苹果桌面摆件。',
          reason: '新的目标补充',
        },
      ],
    });

    expect(store.activeNotes().find((note) => note.id === goal.id)).toMatchObject({
      content: '我手动确认的苹果目标',
      source: 'user',
      suggestedContent: { content: '制作一个苹果桌面摆件。' },
    });
    events.complete();
  });

  it('keeps stream events scoped to their originating session and cancels them on clear', async () => {
    const events = new Subject<ChatStreamEvent>();
    const gateway: ChatGateway = { send: () => events.asObservable() };
    const store = configureWorkspaceStore(new MemoryStorage(), gateway);
    await store.loadDemoWorkspace();
    const appleId = store.activeSessionId()!;
    const hamsterId = 'session-hamster-keepsake';
    const hamsterMessageCount = store.sessions().find((session) => session.id === hamsterId)!
      .messages.length;

    store.sendChatMessage(appleId, '叶片再简化');
    store.selectSession(hamsterId);
    events.next({ type: 'token', token: '正在更新叶片' });
    events.next({ type: 'completed', message: '叶片已简化。' });
    expect(store.activeMessages()).toHaveLength(hamsterMessageCount);

    store.selectSession(appleId);
    expect(store.activeMessages().at(-1)).toMatchObject({
      content: '叶片已简化。',
      status: 'complete',
    });
    expect(events.observed).toBe(true);
    store.clearTransientSessions();
    expect(events.observed).toBe(false);
    expect(store.activeChatBusy()).toBe(false);
  });

  it('restores manual content, position, and z-index from the same session storage key', async () => {
    const storage = new MemoryStorage();
    let store = configureWorkspaceStore(storage);
    await store.loadDemoWorkspace();
    const note = store.activeNotes()[0];
    store.editNote('session-apple-active', note.id, '刷新后仍保留');
    store.moveNote('session-apple-active', note.id, { x: 160, y: 210 });
    store.bringNoteToFront('session-apple-active', note.id);
    const expectedZ = store.activeNotes().find((candidate) => candidate.id === note.id)!.zIndex;

    TestBed.resetTestingModule();
    store = configureWorkspaceStore(storage);
    await store.loadDemoWorkspace();
    const restored = store.activeNotes().find((candidate) => candidate.id === note.id)!;
    expect(restored).toMatchObject({
      content: '刷新后仍保留',
      source: 'user',
      position: { x: 160, y: 210 },
      zIndex: expectedZ,
    });
  });

  it('creates, protects, removes, restores, and persists custom notes', async () => {
    const storage = new MemoryStorage();
    let store = configureWorkspaceStore(storage);
    await store.loadDemoWorkspace();

    const custom = store.addCustomNote('session-apple-active')!;
    expect(custom).toMatchObject({ kind: 'custom', title: '', content: '', source: 'user' });
    expect(store.editNote('session-apple-active', custom.id, '我的自由记录', '观察笔记')).toBe(
      true,
    );
    store.applyStructuredNoteUpdates('session-apple-active', [
      { kind: 'goal', content: 'AI 新目标', reason: '测试更新' },
    ]);
    expect(store.activeNotes().find((note) => note.id === custom.id)).toMatchObject({
      title: '观察笔记',
      content: '我的自由记录',
      suggestedContent: undefined,
    });

    const removed = store.removeCustomNote('session-apple-active', custom.id)!;
    expect(store.activeNotes().some((note) => note.id === custom.id)).toBe(false);
    expect(store.restoreCustomNote('session-apple-active', removed)).toBe(true);

    TestBed.resetTestingModule();
    store = configureWorkspaceStore(storage);
    await store.loadDemoWorkspace();
    expect(store.activeNotes().find((note) => note.id === custom.id)).toMatchObject({
      kind: 'custom',
      title: '观察笔记',
      content: '我的自由记录',
    });
  });

  it('caps one session at twelve notes', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();

    for (let index = 0; index < 6; index += 1) {
      expect(store.addCustomNote('session-apple-active')).not.toBeNull();
    }
    expect(store.activeNotes()).toHaveLength(12);
    expect(store.addCustomNote('session-apple-active')).toBeNull();
  });

  it('ignores malformed localStorage and still loads fixtures', async () => {
    const storage = new MemoryStorage();
    storage.setItem('paperverse:v1:notes:session-apple-active', '{invalid-json');
    const store = configureWorkspaceStore(storage);

    await store.loadDemoWorkspace();
    expect(store.sessions()).toHaveLength(3);
    expect(store.activeNotes()).toHaveLength(6);
  });

  it('confirms a proposal and advances the data-driven Agent workflow', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();
    expect(store.activeAgentTasks().find((task) => task.stage === 'structure')?.status).toBe(
      'working',
    );

    const result = await store.confirmProposal('session-apple-active', 'proposal-apple-b');

    expect(result?.hasStatusUpdate).toBe(true);
    expect(store.activeSession()).toMatchObject({
      finalProposalId: 'proposal-apple-b',
      stage: 'unfold',
      status: 'in-progress',
    });
    expect(store.activeAgentTasks().find((task) => task.stage === 'structure')?.status).toBe(
      'complete',
    );
    expect(store.activeAgentTasks().find((task) => task.stage === 'unfold')?.status).toBe(
      'working',
    );
    expect(store.activeMessages().at(-1)?.content).toContain('Unfold Agent');
  });

  it('refreshes proposals deterministically and creates independent blank sessions', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();

    await store.refreshProposal('session-apple-active', 'proposal-apple-a');
    expect(store.activeProposals()[0].activeRevisionIndex).toBe(1);
    await store.refreshProposal('session-apple-active', 'proposal-apple-a');
    expect(store.activeProposals()[0].activeRevisionIndex).toBe(0);

    const before = store.sessions().length;
    const blank = await store.createBlankSession();
    expect(store.sessions()).toHaveLength(before + 1);
    expect(blank).toMatchObject({ id: 'session-untitled-001', title: '未命名纸模' });
    expect(store.sessions()[0].id).toBe(blank?.id);
    expect(store.activeMessages()[0].content).toContain('想把什么想法折成纸模');
    expect(store.artifacts()).toHaveLength(4);
  });

  it('preserves user-level artifact read state when temporary sessions are cleared and reloaded', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();
    expect(store.markArtifactRead('artifact-apple-archive')).toBe(true);
    store.clearTransientSessions();

    await store.loadDemoWorkspace();
    expect(
      store.artifacts().find((artifact) => artifact.id === 'artifact-apple-archive')?.isUnread,
    ).toBe(false);
    expect(store.sessions()).toHaveLength(3);
  });

  it('rejects unknown IDs and invalid positions without altering state', async () => {
    const store = configureWorkspaceStore();
    await store.loadDemoWorkspace();
    const before = store.sessions();

    expect(store.selectSession('missing')).toBe(false);
    expect(store.editNote('session-apple-active', 'missing', 'x')).toBe(false);
    expect(
      store.moveNote('session-apple-active', store.activeNotes()[0].id, { x: Number.NaN, y: 0 }),
    ).toBe(false);
    expect(await store.refreshProposal('session-apple-active', 'missing')).toBe(false);
    expect(await store.confirmProposal('session-apple-active', 'missing')).toBeNull();
    expect(store.sessions()).toBe(before);
  });
});
