import { DOCUMENT } from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  OnChanges,
  OnDestroy,
  SimpleChanges,
  computed,
  inject,
  input,
  output,
  signal,
} from '@angular/core';

import {
  MASCOT_ACTION_PRIORITY,
  MASCOT_IDLE_TIMEOUT_MS,
  MASCOT_MOTIONS,
  MascotClickReaction,
  MascotCommand,
  MascotMotionId,
  MascotPersistentMode,
} from './mascot-motion';

interface MascotPlayback {
  readonly motion: MascotMotionId;
  readonly frames: readonly number[];
  readonly loop: boolean;
  readonly priority: number;
  readonly onComplete?: () => void;
  cursor: number;
}

type MascotHidePhase = 'folding' | 'holding' | 'unfolding' | 'curious';

const SWAY_DELAYS_MS = [7_200, 11_800, 9_200, 14_800] as const;
const WAKE_PRIORITY = 80;
const HIDE_PRIORITY = 65;
const CLICK_REACTION_PRIORITY = 40;
const MULTI_ACTIVATION_WINDOW_MS = 1_100;
const HIDE_HOLD_MS = 1_600;

@Component({
  selector: 'pv-mascot-guide',
  templateUrl: './mascot-guide.html',
  styleUrl: './mascot-guide.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class MascotGuideComponent implements AfterViewInit, OnChanges, OnDestroy {
  readonly message = input('欢迎来到Paperverse！让我们一起开始创作吧！');
  readonly mode = input<MascotPersistentMode>('idle');
  readonly paused = input(false);
  readonly command = input<MascotCommand | null>(null);

  readonly activated = output<void>();

  protected readonly motion = signal<MascotMotionId>('sway');
  protected readonly frame = signal(0);
  protected readonly sleeping = signal(false);
  protected readonly hiding = signal(false);
  protected readonly bubbleMessage = computed(() =>
    this.sleeping() ? 'Zzz…' : (this.transientMessage() ?? this.message()),
  );
  protected readonly motionRow = computed(() => MASCOT_MOTIONS[this.motion()].row);
  protected readonly ariaLabel = computed(
    () => `纸模小白：${this.bubbleMessage()} 点击后聚焦聊天输入框。`,
  );

  private readonly document = inject(DOCUMENT);
  private readonly transientMessage = signal<string | null>(null);
  private playback: MascotPlayback | null = null;
  private pendingCommand: MascotCommand | null = null;
  private frameTimer: number | null = null;
  private idleTimer: number | null = null;
  private swayTimer: number | null = null;
  private activationTimer: number | null = null;
  private hideHoldTimer: number | null = null;
  private idleRemainingMs = MASCOT_IDLE_TIMEOUT_MS;
  private idleStartedAt = 0;
  private hideHoldRemainingMs = HIDE_HOLD_MS;
  private hideHoldStartedAt = 0;
  private swayIndex = 0;
  private activationCount = 0;
  private hidePhase: MascotHidePhase | null = null;
  private lastClickReaction: MascotClickReaction = 'wave';
  private clickReactionBag = this.shuffleClickReactions(['curious', 'flutter']);
  private lastCommandId: number | null = null;
  private initialized = false;
  private visibilityPaused = false;
  private reducedMotion = false;
  private motionPreference: MediaQueryList | null = null;

  private readonly handleDocumentActivity = (event: Event): void => {
    if (!this.initialized) {
      return;
    }
    const target = event.target as Element | null;
    const originatesFromMascot = Boolean(target?.closest?.('.mascot__character'));
    this.registerActivity(!originatesFromMascot);
  };

  private readonly handleVisibilityChange = (): void => {
    this.visibilityPaused = this.document.visibilityState === 'hidden';
    this.syncPauseState();
  };

  private readonly handleMotionPreference = (event: MediaQueryListEvent): void => {
    this.reducedMotion = event.matches;
    if (this.playback) {
      const current = this.playback;
      this.startPlayback(
        current.motion,
        current.frames,
        current.loop,
        current.priority,
        current.onComplete,
      );
    } else {
      this.resumePersistentState();
    }
  };

  ngAfterViewInit(): void {
    this.initialized = true;
    this.visibilityPaused = this.document.visibilityState === 'hidden';
    const view = this.document.defaultView;
    this.motionPreference = view?.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
    this.reducedMotion = this.motionPreference?.matches ?? false;
    this.motionPreference?.addEventListener('change', this.handleMotionPreference);
    this.document.addEventListener('pointerdown', this.handleDocumentActivity, true);
    this.document.addEventListener('keydown', this.handleDocumentActivity, true);
    this.document.addEventListener('visibilitychange', this.handleVisibilityChange);

    this.playGesture({ id: -1, action: 'wave' }, true);
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (!this.initialized) {
      return;
    }
    if (changes['paused']) {
      this.syncPauseState();
    }
    if (changes['mode']) {
      this.registerActivity();
      this.applyPersistentMode();
    }
    if (changes['command']) {
      const command = this.command();
      if (command && command.id !== this.lastCommandId) {
        this.lastCommandId = command.id;
        this.registerActivity();
        this.playGesture(command);
      }
    }
  }

  ngOnDestroy(): void {
    this.clearAllTimers();
    this.motionPreference?.removeEventListener('change', this.handleMotionPreference);
    this.document.removeEventListener('pointerdown', this.handleDocumentActivity, true);
    this.document.removeEventListener('keydown', this.handleDocumentActivity, true);
    this.document.removeEventListener('visibilitychange', this.handleVisibilityChange);
  }

  protected activate(): void {
    if (this.hiding()) {
      return;
    }

    this.activated.emit();
    this.registerActivity(false);

    if (this.isEffectivelyPaused()) {
      this.resetActivationSequence();
      return;
    }

    if (this.isFoldedOrTransitioning()) {
      this.resetActivationSequence();
      if (this.isWakePlayback()) {
        return;
      }
      const wokeFromSleep = this.sleeping() || this.playback?.motion === 'sleep';
      this.wake(wokeFromSleep ? () => this.playClickReaction('stretch') : undefined);
      return;
    }

    if (!this.canCountActivation()) {
      this.resetActivationSequence();
      return;
    }

    const activationCount = this.recordActivation();
    if (activationCount === 1) {
      this.playClickReaction(this.takeClickReaction());
      return;
    }
    if (activationCount === 3) {
      this.startHideSequence();
    }
  }

  private playGesture(command: MascotCommand, force = false): void {
    if (this.isEffectivelyPaused()) {
      this.queueCommand(command);
      return;
    }
    if (this.hiding()) {
      if (command.action !== 'bow') {
        this.queueCommand(command);
        return;
      }
      this.cancelHideSequence();
    }
    if (this.isFoldedOrTransitioning()) {
      this.queueCommand(command);
      if (!this.isWakePlayback()) {
        this.wake();
      }
      return;
    }
    if (this.playback?.motion === command.action) {
      if (command.message) {
        this.transientMessage.set(command.message);
      }
      return;
    }

    const priority = MASCOT_ACTION_PRIORITY[command.action];
    if (!force && this.playback && priority < this.playback.priority) {
      this.queueCommand(command);
      return;
    }
    this.transientMessage.set(command.message ?? null);
    this.startPlayback(command.action, this.allFrames(command.action), false, priority, () => {
      this.transientMessage.set(null);
      this.resumePersistentState();
    });
  }

  private queueCommand(command: MascotCommand): void {
    if (this.pendingCommand?.action === command.action) {
      this.pendingCommand = command;
      return;
    }
    if (
      !this.pendingCommand ||
      MASCOT_ACTION_PRIORITY[command.action] >= MASCOT_ACTION_PRIORITY[this.pendingCommand.action]
    ) {
      this.pendingCommand = command;
    }
  }

  private applyPersistentMode(): void {
    if (this.isEffectivelyPaused()) {
      return;
    }
    if (this.hiding()) {
      if (this.mode() !== 'thinking') {
        return;
      }
      this.cancelHideSequence();
    }
    if (this.isFoldedOrTransitioning()) {
      if (!this.isWakePlayback()) {
        this.wake();
      }
      return;
    }

    const mode = this.mode();
    if (mode === 'idle') {
      if (this.playback?.motion === 'thinking' || this.playback?.motion === 'waiting') {
        this.stopPlayback();
        this.resumePersistentState();
      } else {
        this.armIdleTimer();
      }
      return;
    }

    this.clearIdleTimer();
    this.clearSwayTimer();
    const priority = MASCOT_ACTION_PRIORITY[mode];
    if (this.playback && this.playback.priority > priority) {
      return;
    }
    this.startPlayback(mode, this.allFrames(mode), true, priority);
  }

  private resumePersistentState(): void {
    if (!this.initialized || this.isEffectivelyPaused() || this.hiding()) {
      return;
    }

    const mode = this.mode();
    const modePriority = mode === 'idle' ? 0 : MASCOT_ACTION_PRIORITY[mode];
    if (this.pendingCommand && MASCOT_ACTION_PRIORITY[this.pendingCommand.action] > modePriority) {
      const pending = this.pendingCommand;
      this.pendingCommand = null;
      this.playGesture(pending);
      return;
    }

    if (mode === 'thinking' || mode === 'waiting') {
      this.applyPersistentMode();
      return;
    }
    if (this.sleeping()) {
      this.startPlayback('sleep', this.allFrames('sleep'), true, MASCOT_ACTION_PRIORITY.sleep);
      return;
    }
    if (this.pendingCommand) {
      const pending = this.pendingCommand;
      this.pendingCommand = null;
      this.playGesture(pending);
      return;
    }

    this.showNeutralFrame();
    this.armIdleTimer();
    this.scheduleSway();
  }

  private beginSleep(): void {
    this.idleTimer = null;
    if (this.mode() !== 'idle' || this.isEffectivelyPaused() || this.sleeping() || this.hiding()) {
      return;
    }
    if (this.playback && this.playback.priority > MASCOT_ACTION_PRIORITY.fold) {
      this.idleRemainingMs = 1_000;
      this.armIdleTimer();
      return;
    }

    this.clearSwayTimer();
    this.startPlayback('fold', this.allFrames('fold'), false, MASCOT_ACTION_PRIORITY.fold, () => {
      this.sleeping.set(true);
      this.startPlayback('sleep', this.allFrames('sleep'), true, MASCOT_ACTION_PRIORITY.sleep);
    });
  }

  private wake(onComplete?: () => void): void {
    if (this.isEffectivelyPaused()) {
      return;
    }
    const currentFoldFrame = this.motion() === 'fold' ? this.frame() : 7;
    this.sleeping.set(false);
    this.clearIdleTimer();
    this.clearSwayTimer();
    const reverseFrames = Array.from({ length: currentFoldFrame + 1 }, (_, index) =>
      Math.max(0, currentFoldFrame - index),
    );
    this.startPlayback('fold', reverseFrames, false, WAKE_PRIORITY, () => {
      this.idleRemainingMs = MASCOT_IDLE_TIMEOUT_MS;
      if (onComplete) {
        onComplete();
      } else {
        this.resumePersistentState();
      }
    });
  }

  private registerActivity(allowWake = true): void {
    this.clearIdleTimer(false);
    this.idleRemainingMs = MASCOT_IDLE_TIMEOUT_MS;
    if (this.hiding()) {
      return;
    }
    if (allowWake && this.isFoldedOrTransitioning() && !this.isEffectivelyPaused()) {
      if (!this.isWakePlayback()) {
        this.wake();
      }
      return;
    }
    if (this.mode() === 'idle' && !this.isEffectivelyPaused()) {
      this.armIdleTimer();
    }
  }

  private canCountActivation(): boolean {
    if (this.mode() === 'thinking') {
      return false;
    }
    if (!this.playback) {
      return this.mode() === 'idle' || this.mode() === 'waiting';
    }
    return (['sway', 'waiting', 'wave', 'curious', 'flutter'] as MascotMotionId[]).includes(
      this.playback.motion,
    );
  }

  private recordActivation(): number {
    this.activationCount += 1;
    if (this.activationCount === 1) {
      this.clearActivationTimer();
      this.activationTimer = this.setTimeout(
        () => this.resetActivationSequence(),
        MULTI_ACTIVATION_WINDOW_MS,
      );
    }
    return this.activationCount;
  }

  private resetActivationSequence(): void {
    this.clearActivationTimer();
    this.activationCount = 0;
  }

  private takeClickReaction(): MascotClickReaction {
    if (this.clickReactionBag.length === 0) {
      this.clickReactionBag = this.shuffleClickReactions(['wave', 'curious', 'flutter']);
      if (this.clickReactionBag[0] === this.lastClickReaction) {
        [this.clickReactionBag[0], this.clickReactionBag[1]] = [
          this.clickReactionBag[1],
          this.clickReactionBag[0],
        ];
      }
    }

    const reaction = this.clickReactionBag.shift() ?? 'curious';
    this.lastClickReaction = reaction;
    return reaction;
  }

  private shuffleClickReactions(reactions: readonly MascotClickReaction[]): MascotClickReaction[] {
    const shuffled = [...reactions];
    for (let index = shuffled.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [shuffled[index], shuffled[swapIndex]] = [shuffled[swapIndex], shuffled[index]];
    }
    return shuffled;
  }

  private playClickReaction(reaction: MascotClickReaction | 'stretch'): void {
    if (this.isEffectivelyPaused()) {
      return;
    }
    this.clearSwayTimer();
    this.transientMessage.set(null);
    this.startPlayback(reaction, this.allFrames(reaction), false, CLICK_REACTION_PRIORITY, () =>
      this.resumePersistentState(),
    );
  }

  private startHideSequence(): void {
    this.resetActivationSequence();
    if (!this.canCountActivation() || this.isEffectivelyPaused() || this.hiding()) {
      return;
    }

    this.hiding.set(true);
    this.hidePhase = 'folding';
    this.sleeping.set(false);
    this.transientMessage.set(null);
    this.clearIdleTimer();
    this.clearSwayTimer();
    this.startPlayback('fold', this.allFrames('fold'), false, HIDE_PRIORITY, () =>
      this.beginHideHold(),
    );
  }

  private beginHideHold(): void {
    if (!this.hiding()) {
      return;
    }
    this.hidePhase = 'holding';
    this.motion.set('fold');
    this.frame.set(7);
    this.transientMessage.set('藏好啦。');
    this.hideHoldRemainingMs = HIDE_HOLD_MS;
    this.armHideHoldTimer();
  }

  private armHideHoldTimer(): void {
    if (
      !this.hiding() ||
      this.hidePhase !== 'holding' ||
      this.hideHoldTimer !== null ||
      this.isEffectivelyPaused()
    ) {
      return;
    }
    this.hideHoldStartedAt = Date.now();
    this.hideHoldTimer = this.setTimeout(() => this.finishHideHold(), this.hideHoldRemainingMs);
  }

  private finishHideHold(): void {
    this.hideHoldTimer = null;
    if (!this.hiding()) {
      return;
    }
    this.hideHoldRemainingMs = HIDE_HOLD_MS;
    this.hidePhase = 'unfolding';
    this.transientMessage.set(null);
    const reverseFrames = [...this.allFrames('fold')].reverse();
    this.startPlayback('fold', reverseFrames, false, HIDE_PRIORITY, () => {
      if (!this.hiding()) {
        return;
      }
      this.hidePhase = 'curious';
      this.lastClickReaction = 'curious';
      this.clickReactionBag = this.clickReactionBag.filter((reaction) => reaction !== 'curious');
      this.startPlayback('curious', this.allFrames('curious'), false, CLICK_REACTION_PRIORITY, () =>
        this.finishHideSequence(),
      );
    });
  }

  private finishHideSequence(): void {
    if (!this.hiding()) {
      return;
    }
    this.clearHideHoldTimer();
    this.hideHoldRemainingMs = HIDE_HOLD_MS;
    this.hidePhase = null;
    this.hiding.set(false);
    this.transientMessage.set(null);
    this.resumePersistentState();
  }

  private cancelHideSequence(): void {
    if (!this.hiding()) {
      return;
    }
    this.clearHideHoldTimer();
    this.hideHoldRemainingMs = HIDE_HOLD_MS;
    this.hidePhase = null;
    this.hiding.set(false);
    this.transientMessage.set(null);
    this.resetActivationSequence();
  }

  private startPlayback(
    motion: MascotMotionId,
    frames: readonly number[],
    loop: boolean,
    priority: number,
    onComplete?: () => void,
  ): void {
    this.clearFrameTimer();
    this.playback = { motion, frames, loop, priority, onComplete, cursor: 0 };
    this.motion.set(motion);

    if (this.reducedMotion) {
      const terminalFrame = frames.at(-1) ?? 0;
      const representativeFrame = MASCOT_MOTIONS[motion].reducedMotionFrame;
      this.frame.set(loop || motion !== 'fold' ? representativeFrame : terminalFrame);
      if (!loop) {
        if (motion === 'fold') {
          this.completePlayback();
        } else {
          this.frameTimer = this.setTimeout(() => this.completePlayback(), 520);
        }
      }
      return;
    }

    this.frame.set(frames[0] ?? 0);
    this.scheduleCurrentFrame();
  }

  private scheduleCurrentFrame(): void {
    if (!this.playback || this.isEffectivelyPaused()) {
      return;
    }
    const frame = this.playback.frames[this.playback.cursor] ?? 0;
    const duration = MASCOT_MOTIONS[this.playback.motion].durationsMs[frame] ?? 180;
    this.frameTimer = this.setTimeout(() => this.advancePlayback(), duration);
  }

  private advancePlayback(): void {
    this.frameTimer = null;
    const playback = this.playback;
    if (!playback) {
      return;
    }
    if (playback.cursor + 1 < playback.frames.length) {
      playback.cursor += 1;
    } else if (playback.loop) {
      playback.cursor = 0;
    } else {
      this.completePlayback();
      return;
    }
    this.frame.set(playback.frames[playback.cursor] ?? 0);
    this.scheduleCurrentFrame();
  }

  private completePlayback(): void {
    const onComplete = this.playback?.onComplete;
    this.clearFrameTimer();
    this.playback = null;
    onComplete?.();
  }

  private stopPlayback(): void {
    this.clearFrameTimer();
    this.playback = null;
  }

  private showNeutralFrame(): void {
    this.stopPlayback();
    this.motion.set('sway');
    this.frame.set(0);
  }

  private scheduleSway(): void {
    this.clearSwayTimer();
    if (
      this.mode() !== 'idle' ||
      this.sleeping() ||
      this.hiding() ||
      this.playback ||
      this.isEffectivelyPaused()
    ) {
      return;
    }
    const delay = SWAY_DELAYS_MS[this.swayIndex % SWAY_DELAYS_MS.length];
    this.swayIndex += 1;
    this.swayTimer = this.setTimeout(() => {
      this.swayTimer = null;
      if (this.mode() === 'idle' && !this.playback && !this.sleeping() && !this.hiding()) {
        this.startPlayback('sway', this.allFrames('sway'), false, MASCOT_ACTION_PRIORITY.sway, () =>
          this.resumePersistentState(),
        );
      }
    }, delay);
  }

  private armIdleTimer(): void {
    if (this.idleTimer !== null) {
      return;
    }
    if (this.mode() !== 'idle' || this.sleeping() || this.hiding() || this.isEffectivelyPaused()) {
      return;
    }
    this.idleStartedAt = Date.now();
    this.idleTimer = this.setTimeout(() => this.beginSleep(), this.idleRemainingMs);
  }

  private syncPauseState(): void {
    if (this.isEffectivelyPaused()) {
      this.resetActivationSequence();
      this.clearFrameTimer();
      this.clearSwayTimer();
      this.clearIdleTimer(true);
      this.clearHideHoldTimer(true);
      return;
    }
    if (this.hiding() && this.hidePhase === 'holding') {
      this.armHideHoldTimer();
      return;
    }
    if (this.playback) {
      this.scheduleCurrentFrame();
    } else {
      this.resumePersistentState();
    }
  }

  private isEffectivelyPaused(): boolean {
    return this.paused() || this.visibilityPaused;
  }

  private isFoldedOrTransitioning(): boolean {
    return (
      this.sleeping() ||
      this.motion() === 'fold' ||
      this.playback?.motion === 'sleep' ||
      this.playback?.motion === 'fold'
    );
  }

  private isWakePlayback(): boolean {
    return this.playback?.motion === 'fold' && this.playback.priority === WAKE_PRIORITY;
  }

  private allFrames(motion: MascotMotionId): readonly number[] {
    return MASCOT_MOTIONS[motion].durationsMs.map((_, index) => index);
  }

  private clearFrameTimer(): void {
    if (this.frameTimer !== null) {
      this.document.defaultView?.clearTimeout(this.frameTimer);
      this.frameTimer = null;
    }
  }

  private clearIdleTimer(captureRemaining = false): void {
    if (this.idleTimer !== null) {
      if (captureRemaining) {
        this.idleRemainingMs = Math.max(
          0,
          this.idleRemainingMs - (Date.now() - this.idleStartedAt),
        );
      }
      this.document.defaultView?.clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  private clearSwayTimer(): void {
    if (this.swayTimer !== null) {
      this.document.defaultView?.clearTimeout(this.swayTimer);
      this.swayTimer = null;
    }
  }

  private clearActivationTimer(): void {
    if (this.activationTimer !== null) {
      this.document.defaultView?.clearTimeout(this.activationTimer);
      this.activationTimer = null;
    }
  }

  private clearHideHoldTimer(captureRemaining = false): void {
    if (this.hideHoldTimer !== null) {
      if (captureRemaining) {
        this.hideHoldRemainingMs = Math.max(
          0,
          this.hideHoldRemainingMs - (Date.now() - this.hideHoldStartedAt),
        );
      }
      this.document.defaultView?.clearTimeout(this.hideHoldTimer);
      this.hideHoldTimer = null;
    }
  }

  private clearAllTimers(): void {
    this.clearFrameTimer();
    this.clearIdleTimer();
    this.clearSwayTimer();
    this.clearActivationTimer();
    this.clearHideHoldTimer();
  }

  private setTimeout(callback: () => void, delay: number): number | null {
    return this.document.defaultView?.setTimeout(callback, delay) ?? null;
  }
}
