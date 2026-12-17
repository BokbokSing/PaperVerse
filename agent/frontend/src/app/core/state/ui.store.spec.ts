import { TestBed } from '@angular/core/testing';

import { UiStore } from './ui.store';

describe('UiStore', () => {
  it('keeps base view, overlay, notifications, and toast as separate state', () => {
    const store = TestBed.inject(UiStore);
    expect(store.baseView()).toBe('landing');

    store.enterActiveWorkspace();
    store.loadDemoNotifications();
    store.openOverlay({ type: 'profile' });
    const toastId = store.showToast({ message: '已保存', tone: 'success' });

    expect(store.baseView()).toBe('desktop-active');
    expect(store.overlay()).toEqual({ type: 'profile' });
    expect(store.notifications()).toEqual({ hasStatusUpdate: false, unreadCount: 1 });
    expect(store.toast()?.id).toBe(toastId);

    store.flagWorkshopStatusUpdate();
    store.clearGalleryUnread();
    store.closeOverlay();
    expect(store.notifications()).toEqual({ hasStatusUpdate: true, unreadCount: 0 });
    expect(store.baseView()).toBe('desktop-active');
  });

  it('resets only ephemeral UI state when returning to Landing', () => {
    const store = TestBed.inject(UiStore);
    store.enterActiveWorkspace();
    store.openOverlay({ type: 'settings' });
    store.setDropdownOpen(true);
    store.flagWorkshopStatusUpdate();

    store.returnToLanding();
    expect(store.baseView()).toBe('landing');
    expect(store.overlay()).toBeNull();
    expect(store.dropdownOpen()).toBe(false);
    expect(store.notifications()).toEqual({ hasStatusUpdate: false, unreadCount: 0 });
  });

  it('serializes tool exit and entry while retaining only the latest rapid target', () => {
    const store = TestBed.inject(UiStore);
    store.enterActiveWorkspace();
    store.loadDemoNotifications();

    store.requestTool('tablet');
    expect(store.activeTool()).toBe('tablet');
    expect(store.baseView()).toBe('tablet-status');
    expect(store.toolPhase()).toBe('entering');

    store.requestTool('gallery');
    store.requestTool('desktop');
    expect(store.pendingTool()).toBe('desktop');
    store.completeToolAnimation();
    expect(store.activeTool()).toBe('tablet');
    expect(store.toolPhase()).toBe('exiting');
    expect(store.baseView()).toBe('tablet-status');

    store.completeToolAnimation();
    expect(store.activeTool()).toBe('desktop');
    expect(store.baseView()).toBe('desktop-active');
    expect(store.toolPhase()).toBe('idle');
  });

  it('clears a tool notification only when that tool starts becoming visible', () => {
    const store = TestBed.inject(UiStore);
    store.enterActiveWorkspace();
    store.loadDemoNotifications();
    store.flagWorkshopStatusUpdate();

    store.requestTool('gallery');
    expect(store.notifications()).toEqual({ hasStatusUpdate: true, unreadCount: 0 });
    store.completeToolAnimation();
    store.requestTool('tablet');
    expect(store.toolPhase()).toBe('exiting');
    expect(store.notifications().hasStatusUpdate).toBe(true);
    store.completeToolAnimation();
    expect(store.activeTool()).toBe('tablet');
    expect(store.notifications().hasStatusUpdate).toBe(false);
    store.completeToolAnimation();
    expect(store.toolPhase()).toBe('idle');
  });
});
