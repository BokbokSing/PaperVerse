import { ChatMessage } from './chat.models';
import { IsoTimestamp, PercentPoint, Point } from './common.models';

export type SessionStatus =
  | 'draft'
  | 'analyzing'
  | 'ready'
  | 'in-progress'
  | 'complete'
  | 'failed'
  | 'cancelled';
export type WorkflowStage =
  'intent' | 'vision' | 'structure' | 'unfold' | 'texture' | 'quality' | 'assembly';

export interface ReferenceImage {
  readonly src: string;
  readonly alt: string;
  readonly source: 'figma' | 'upload';
  readonly fileName?: string;
}

export type StructuredStickyNoteKind =
  'goal' | 'summary' | 'material' | 'structure' | 'simplification' | 'steps';
export type StickyNoteKind = StructuredStickyNoteKind | 'custom';
export type StickyNoteSource = 'ai' | 'user';
export type StickyNoteColor = 'mint' | 'yellow' | 'pink' | 'blue' | 'lilac';

export interface StickyNoteSuggestion {
  readonly content: string;
  readonly reason: string;
  readonly generatedAt: IsoTimestamp;
  readonly sourceMessageId?: string;
}

export interface StickyNote {
  readonly id: string;
  readonly kind: StickyNoteKind;
  readonly title: string;
  readonly content: string;
  readonly color: StickyNoteColor;
  readonly position: Point;
  readonly zIndex: number;
  readonly source: StickyNoteSource;
  readonly lastUpdatedAt: IsoTimestamp;
  readonly highlightedAt?: IsoTimestamp;
  readonly suggestedContent?: StickyNoteSuggestion;
}

export interface ProposalRevision {
  readonly id: string;
  readonly image: string;
  readonly imageAlt: string;
  readonly manufacturability: number;
  readonly recommendedStructure: string;
  readonly structureDetail: string;
  readonly riskLabel: string;
  readonly riskDetail: string;
  readonly summary: string;
}

export interface Proposal {
  readonly id: string;
  readonly label: 'A' | 'B';
  readonly title: string;
  readonly revisions: readonly ProposalRevision[];
  readonly activeRevisionIndex: number;
}

export type AgentCategory = 'document' | 'making';
export type AgentStatus = 'waiting' | 'working' | 'complete' | 'blocked';
export type AgentAnimationState = 'idle' | 'typing' | 'crafting' | 'checking';

export interface AgentLog {
  readonly id: string;
  readonly timestamp: IsoTimestamp;
  readonly message: string;
  readonly level: 'info' | 'success' | 'warning' | 'error';
}

export interface AgentTask {
  readonly id: string;
  readonly name: string;
  readonly category: AgentCategory;
  readonly stage: WorkflowStage;
  readonly status: AgentStatus;
  readonly progress: number;
  readonly currentTask: string;
  readonly summary: string;
  readonly logs: readonly AgentLog[];
  /** @deprecated V1 static-scene compatibility; V2 assigns 3D slots from sessionId + Agent id. */
  readonly scenePosition?: PercentPoint;
  readonly animationState: AgentAnimationState;
  readonly capabilities: readonly string[];
}

export type AgentWorkRecordStatus = 'queued' | 'running' | 'complete' | 'failed';

export interface AgentWorkArtifact {
  readonly id: string;
  readonly label: string;
  readonly kind: 'analysis' | 'model' | 'blueprint' | 'report';
  readonly url?: string;
}

export interface AgentWorkRecordEntry {
  readonly id: string;
  readonly stage: WorkflowStage;
  readonly status: AgentWorkRecordStatus;
  readonly startedAt?: IsoTimestamp;
  readonly completedAt?: IsoTimestamp;
  readonly durationMs?: number;
  readonly input: string;
  readonly output?: string;
  readonly artifacts: readonly AgentWorkArtifact[];
  readonly error?: string;
  readonly nextStep?: string;
}

export interface AgentWorkRecord {
  readonly sessionId: string;
  readonly agentId: string;
  readonly fetchedAt: IsoTimestamp;
  readonly entries: readonly AgentWorkRecordEntry[];
}

export interface CoordinationEvent {
  readonly id: string;
  readonly timestamp: IsoTimestamp;
  readonly title: string;
  readonly summary: string;
  readonly tone: 'info' | 'success' | 'warning' | 'error';
}

export interface CoordinationSnapshot {
  readonly state: 'waiting' | 'working' | 'complete' | 'attention' | 'failed';
  readonly title: string;
  readonly summary: string;
  readonly updatedAt: IsoTimestamp;
  readonly round: number;
  readonly messageCount: number;
  readonly toolCallCount: number;
  readonly apiCallCount: number;
  readonly noProgressSeconds: number;
  readonly artifactCount: number;
  readonly qualityScore?: number;
  readonly events: readonly CoordinationEvent[];
}

export interface CreationSession {
  readonly id: string;
  readonly title: string;
  readonly status: SessionStatus;
  readonly stage: WorkflowStage;
  readonly referenceImage: ReferenceImage | null;
  readonly messages: readonly ChatMessage[];
  readonly notes: readonly StickyNote[];
  readonly proposals: readonly Proposal[];
  readonly selectedProposalId: string | null;
  readonly finalProposalId: string | null;
  readonly agentTasks: readonly AgentTask[];
  readonly suggestedPrompts: readonly string[];
  readonly createdAt: IsoTimestamp;
  readonly updatedAt: IsoTimestamp;
  readonly origin: 'demo' | 'user';
  /** Product BFF identifiers. They are absent only while a new draft has not been submitted. */
  readonly backendRunId?: string;
  readonly backendProjectId?: string;
  readonly executionProfile?: 'mac_local' | 'dgx_cuda';
  readonly backendStatus?: string;
  /** Live, evidence-backed projection of the NemoHermes planning/repair plane. */
  readonly coordination?: CoordinationSnapshot;
}

export interface StructuredNoteUpdate {
  readonly kind: StructuredStickyNoteKind;
  readonly content: string;
  readonly reason: string;
}

export interface WorkflowAdvanceResult {
  readonly agentTasks: readonly AgentTask[];
  readonly stage: WorkflowStage;
  readonly sessionStatus: SessionStatus;
  readonly assistantMessage: string;
  readonly hasStatusUpdate: boolean;
}
