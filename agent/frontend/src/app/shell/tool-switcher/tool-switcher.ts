import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';

import { ToolNotification, WorkspaceTool } from '../../core/models';

@Component({
  selector: 'pv-tool-switcher',
  templateUrl: './tool-switcher.html',
  styleUrl: './tool-switcher.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ToolSwitcherComponent {
  readonly activeTool = input<WorkspaceTool>('desktop');
  readonly notifications = input.required<ToolNotification>();
  readonly toolSelected = output<WorkspaceTool>();
}
