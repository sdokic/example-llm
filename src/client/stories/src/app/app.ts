import { ChangeDetectionStrategy, Component, OnInit, inject } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { Availability } from './shell/availability';
import { Notices } from './shell/notices';
import { ThemeService } from './shell/theme.service';
import { ModelStore } from './state/model.store';

/** The navigation list. Later cases add their routes here. */
export const NAV_ITEMS = [
  { path: '/write', label: 'Write' },
  { path: '/tokens', label: 'Tokens' },
  { path: '/next', label: 'Next token' },
  { path: '/training', label: 'Training' },
  { path: '/attention', label: 'Attention' },
];

@Component({
  selector: 'app-root',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterOutlet, RouterLink, RouterLinkActive, Availability, Notices],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  protected readonly model = inject(ModelStore);
  protected readonly theme = inject(ThemeService);
  protected readonly nav = NAV_ITEMS;

  ngOnInit(): void {
    void this.model.load();
  }
}
