import { TestBed } from '@angular/core/testing';

import { MascotGuideComponent } from './mascot-guide';

describe('MascotGuideComponent', () => {
  beforeEach(() => vi.useFakeTimers());

  afterEach(() => {
    TestBed.resetTestingModule();
    vi.useRealTimers();
  });

  it('waves on entry, then resumes the persistent waiting loop', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.componentRef.setInput('mode', 'waiting');
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    expect(character.dataset['motion']).toBe('wave');

    vi.advanceTimersByTime(1_500);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('waiting');
  });

  it('keeps a thinking loop on activation and lets an error bow interrupt it', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    const activated = vi.fn();
    fixture.componentInstance.activated.subscribe(activated);
    fixture.detectChanges();
    fixture.componentRef.setInput('mode', 'thinking');
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    character.click();
    fixture.detectChanges();
    expect(activated).toHaveBeenCalledOnce();
    expect(character.dataset['motion']).toBe('thinking');

    fixture.componentRef.setInput('command', {
      id: 1,
      action: 'bow',
      message: '回复中断，请重试。',
    });
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('bow');
    expect(fixture.nativeElement.querySelector('.mascot__bubble p').textContent).toContain(
      '回复中断',
    );

    vi.advanceTimersByTime(1_700);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('thinking');
  });

  it('folds into a sleeping cube and stretches only after a direct activation', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();
    vi.advanceTimersByTime(1_500);
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    vi.advanceTimersByTime(62_000);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sleep');
    expect(character.dataset['sleeping']).toBe('true');
    expect(fixture.nativeElement.querySelector('.mascot__bubble p').textContent).toContain('Zzz');

    character.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
    vi.advanceTimersByTime(2_000);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sleep');

    character.click();
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('fold');
    vi.advanceTimersByTime(1_800);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('stretch');
    expect(character.dataset['sleeping']).toBe('false');
  });

  it('reverses from the current fold frame when activity arrives mid-transition', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();
    vi.advanceTimersByTime(1_500);
    vi.advanceTimersByTime(60_000);
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    expect(character.dataset['motion']).toBe('fold');
    vi.advanceTimersByTime(520);
    fixture.detectChanges();
    const interruptedFrame = Number(character.dataset['frame']);
    expect(interruptedFrame).toBeGreaterThan(0);
    expect(interruptedFrame).toBeLessThan(7);

    character.click();
    vi.advanceTimersByTime(900);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sway');
  });

  it('draws click reactions from a no-repeat bag and does not restart on the second activation', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    character.click();
    fixture.detectChanges();
    const firstReaction = character.dataset['motion'];
    expect(['curious', 'flutter']).toContain(firstReaction);

    character.click();
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe(firstReaction);

    vi.advanceTimersByTime(1_101);
    character.click();
    fixture.detectChanges();
    expect(['curious', 'flutter']).toContain(character.dataset['motion']);
    expect(character.dataset['motion']).not.toBe(firstReaction);
  });

  it('folds, hides as a pure cube, unfolds, and looks curious on three quick activations', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    const activated = vi.fn();
    fixture.componentInstance.activated.subscribe(activated);
    fixture.detectChanges();
    vi.advanceTimersByTime(1_500);

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    character.click();
    character.click();
    character.click();
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('fold');
    expect(character.dataset['hiding']).toBe('true');
    expect(character.dataset['sleeping']).toBe('false');

    vi.advanceTimersByTime(1_780);
    fixture.detectChanges();
    expect(character.dataset['frame']).toBe('7');
    expect(fixture.nativeElement.querySelector('.mascot__bubble p').textContent).toContain(
      '藏好啦',
    );

    character.click();
    expect(activated).toHaveBeenCalledTimes(3);
    vi.advanceTimersByTime(1_600);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('fold');
    expect(fixture.nativeElement.querySelector('.mascot__bubble p').textContent).not.toContain(
      '藏好啦',
    );

    vi.advanceTimersByTime(1_780);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('curious');
    expect(character.dataset['hiding']).toBe('true');

    vi.advanceTimersByTime(1_600);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sway');
    expect(character.dataset['hiding']).toBe('false');
  });

  it('does not count a triple activation during thinking or an error bow', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();
    fixture.componentRef.setInput('mode', 'thinking');
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    character.click();
    character.click();
    character.click();
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('thinking');
    expect(character.dataset['hiding']).toBe('false');

    fixture.componentRef.setInput('mode', 'idle');
    fixture.componentRef.setInput('command', { id: 2, action: 'bow' });
    fixture.detectChanges();
    character.click();
    character.click();
    character.click();
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('bow');
    expect(character.dataset['hiding']).toBe('false');
  });

  it('wakes from background activity without inserting the direct-click stretch', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();
    vi.advanceTimersByTime(1_500);
    vi.advanceTimersByTime(62_000);
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    expect(character.dataset['motion']).toBe('sleep');

    document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('fold');
    vi.advanceTimersByTime(1_800);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sway');
  });

  it('pauses both playback and the idle deadline while an overlay is open', () => {
    const fixture = TestBed.createComponent(MascotGuideComponent);
    fixture.detectChanges();
    fixture.componentRef.setInput('paused', true);
    fixture.detectChanges();

    const character = fixture.nativeElement.querySelector(
      '.mascot__character',
    ) as HTMLButtonElement;
    vi.advanceTimersByTime(120_000);
    fixture.detectChanges();
    expect(character.dataset['sleeping']).toBe('false');

    fixture.componentRef.setInput('paused', false);
    fixture.detectChanges();
    vi.advanceTimersByTime(64_000);
    fixture.detectChanges();
    expect(character.dataset['motion']).toBe('sleep');
  });
});
