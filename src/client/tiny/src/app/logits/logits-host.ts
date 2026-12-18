import { ChangeDetectionStrategy, Component, ViewContainerRef, effect, input, viewChild } from '@angular/core';
import type { LogitsPart } from './logits-card';

/** Loads the final norm or logits card on demand so it does not grow the initial bundle. */
@Component({
  selector: 'app-logits-host',
  template: '<ng-container #host />',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LogitsHost {
  readonly part = input<LogitsPart>('norm');
  private readonly host = viewChild('host', { read: ViewContainerRef });

  constructor() {
    effect(() => {
      const host = this.host();
      if (!host || host.length > 0) return;
      void import('./logits-card').then((m) => {
        if (host.length === 0) host.createComponent(m.LogitsCard).setInput('part', this.part());
      });
    });
  }
}
