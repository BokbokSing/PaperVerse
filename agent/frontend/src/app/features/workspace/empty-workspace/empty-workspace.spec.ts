import { TestBed } from '@angular/core/testing';

import { EmptyWorkspaceComponent } from './empty-workspace';

describe('EmptyWorkspaceComponent', () => {
  it('renders one real DGX creation form and emits the entered goal', () => {
    const fixture = TestBed.createComponent(EmptyWorkspaceComponent);
    const created = vi.fn();
    fixture.componentInstance.createRequested.subscribe(created);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('.empty-workspace').dataset.emptyMode).toBe(
      'global',
    );
    expect(fixture.nativeElement.querySelector('h1').textContent).toContain('第一个纸模项目');

    const textarea = fixture.nativeElement.querySelector('textarea') as HTMLTextAreaElement;
    textarea.value = '制作一个香蕉纸模';
    textarea.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    const create = fixture.nativeElement.querySelector('.empty-workspace__blank button') as HTMLButtonElement;
    expect(create.disabled).toBe(false);
    create.click();
    expect(created).toHaveBeenCalledWith({
      prompt: '制作一个香蕉纸模',
      manufacturingRoute: 'template',
      includeCrossViewCartoon: false,
    });

    const crossView = fixture.nativeElement.querySelector(
      'input[name="include-cross-view-cartoon"]',
    ) as HTMLInputElement;
    crossView.click();
    create.click();
    expect(created).toHaveBeenLastCalledWith({
      prompt: '制作一个香蕉纸模',
      manufacturingRoute: 'template',
      includeCrossViewCartoon: true,
    });

    const partfield = fixture.nativeElement.querySelector(
      'input[value="partfield_mc"]',
    ) as HTMLInputElement;
    partfield.click();
    create.click();
    expect(created).toHaveBeenLastCalledWith({
      prompt: '制作一个香蕉纸模',
      manufacturingRoute: 'partfield_mc',
      includeCrossViewCartoon: true,
    });

    const house = fixture.nativeElement.querySelector(
      'input[value="house_v22"]',
    ) as HTMLInputElement;
    house.click();
    fixture.detectChanges();
    expect(crossView.disabled).toBe(true);
    create.click();
    expect(created).toHaveBeenLastCalledWith({
      prompt: '制作一个香蕉纸模',
      manufacturingRoute: 'house_v22',
      includeCrossViewCartoon: false,
    });
  });

  it('renders project-level empty copy and forwards the upload trigger', () => {
    const fixture = TestBed.createComponent(EmptyWorkspaceComponent);
    const requested = vi.fn();
    fixture.componentRef.setInput('mode', 'project');
    fixture.componentInstance.imageRequested.subscribe(requested);
    fixture.detectChanges();

    const uploadButton = fixture.nativeElement.querySelector(
      '.starter-card button',
    ) as HTMLButtonElement;
    uploadButton.click();

    expect(fixture.nativeElement.querySelector('.empty-workspace').dataset.emptyMode).toBe(
      'project',
    );
    expect(fixture.nativeElement.querySelector('h1').textContent).toContain('这个纸模项目');
    expect(fixture.nativeElement.querySelector('.empty-workspace__blank').textContent).toContain('DGX CUDA');
    expect(requested).toHaveBeenCalledWith(uploadButton);
  });
});
