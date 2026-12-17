export type MascotPersistentMode = 'idle' | 'thinking' | 'waiting';
export type MascotGesture = 'wave' | 'nod' | 'cheer' | 'bow';
export type MascotClickReaction = 'wave' | 'curious' | 'flutter';
export type MascotMotionId =
  | 'sway'
  | MascotGesture
  | 'thinking'
  | 'waiting'
  | 'fold'
  | 'sleep'
  | 'curious'
  | 'flutter'
  | 'stretch';

export interface MascotCommand {
  readonly id: number;
  readonly action: MascotGesture;
  readonly message?: string;
}

export interface MascotMotionSpec {
  readonly row: number;
  readonly durationsMs: readonly number[];
  readonly loop: boolean;
  readonly reducedMotionFrame: number;
}

export const MASCOT_IDLE_TIMEOUT_MS = 60_000;

export const MASCOT_MOTIONS: Readonly<Record<MascotMotionId, MascotMotionSpec>> = {
  sway: {
    row: 0,
    durationsMs: [180, 160, 160, 180, 160, 160, 220, 320],
    loop: false,
    reducedMotionFrame: 0,
  },
  wave: {
    row: 1,
    durationsMs: [150, 150, 150, 150, 150, 150, 220, 360],
    loop: false,
    reducedMotionFrame: 4,
  },
  nod: {
    row: 2,
    durationsMs: [150, 150, 150, 150, 150, 150, 220, 360],
    loop: false,
    reducedMotionFrame: 4,
  },
  cheer: {
    row: 3,
    durationsMs: [150, 150, 150, 150, 150, 150, 220, 360],
    loop: false,
    reducedMotionFrame: 4,
  },
  bow: {
    row: 4,
    durationsMs: [160, 160, 160, 180, 180, 180, 220, 380],
    loop: false,
    reducedMotionFrame: 4,
  },
  thinking: {
    row: 5,
    durationsMs: [190, 190, 190, 190, 190, 190, 190, 260],
    loop: true,
    reducedMotionFrame: 3,
  },
  waiting: {
    row: 6,
    durationsMs: [260, 260, 260, 260, 260, 260, 260, 420],
    loop: true,
    reducedMotionFrame: 2,
  },
  fold: {
    row: 7,
    durationsMs: [160, 160, 180, 180, 200, 220, 260, 420],
    loop: false,
    reducedMotionFrame: 7,
  },
  sleep: {
    row: 8,
    durationsMs: [520, 420, 420, 560, 420, 420, 520, 760],
    loop: true,
    reducedMotionFrame: 0,
  },
  curious: {
    row: 9,
    durationsMs: [150, 160, 180, 210, 180, 160, 200, 360],
    loop: false,
    reducedMotionFrame: 3,
  },
  flutter: {
    row: 10,
    durationsMs: [110, 110, 110, 110, 110, 110, 170, 320],
    loop: false,
    reducedMotionFrame: 5,
  },
  stretch: {
    row: 11,
    durationsMs: [170, 180, 200, 220, 220, 180, 220, 380],
    loop: false,
    reducedMotionFrame: 4,
  },
};

export const MASCOT_ACTION_PRIORITY: Readonly<Record<MascotMotionId, number>> = {
  bow: 90,
  thinking: 70,
  waiting: 60,
  cheer: 50,
  nod: 40,
  wave: 40,
  curious: 40,
  flutter: 40,
  stretch: 40,
  sway: 20,
  fold: 10,
  sleep: 10,
};
