import { IsoTimestamp } from './common.models';
import type { CreationSession } from './workspace.models';

export type ChatRole = 'user' | 'assistant' | 'system';
export type ChatMessageStatus = 'complete' | 'thinking' | 'streaming' | 'error';

export interface ChatMessage {
  readonly id: string;
  readonly role: ChatRole;
  readonly content: string;
  readonly status: ChatMessageStatus;
  readonly createdAt: IsoTimestamp;
  readonly durationLabel?: string;
}

export interface ChatRequest {
  readonly sessionId: string;
  readonly runId?: string;
  readonly messageId: string;
  readonly text: string;
  readonly file?: File;
  readonly manufacturingRoute?: ManufacturingRoute;
  readonly includeCrossViewCartoon?: boolean;
}

export type ManufacturingRoute = 'template' | 'vsa_layer_a' | 'partfield_mc' | 'house_v22';

export type ChatStreamEvent =
  | { readonly type: 'thinking'; readonly label: string }
  | { readonly type: 'token'; readonly token: string }
  | {
      readonly type: 'structured-summary';
      readonly updates: readonly StructuredSummaryUpdate[];
    }
  | { readonly type: 'completed'; readonly message: string }
  | { readonly type: 'navigation'; readonly target: 'progress' | 'artifacts' }
  | { readonly type: 'session-update'; readonly session: CreationSession }
  | { readonly type: 'error'; readonly message: string };

export interface StructuredSummaryUpdate {
  readonly noteKind: string;
  readonly content: string;
  readonly reason: string;
}
