import { ChangeDetectionStrategy, Component, ViewContainerRef, effect, viewChild } from '@angular/core';

/** Loads the feed-forward card on demand so it does not grow the initial bundle. */
@Component({
  selector: 'app-ffn-host',
  template: '<ng-container #host />',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FfnHost {
  private readonly host = viewChild('host', { read: ViewContainerRef });

  constructor() {
    effect(() => {
      const host = this.host();
      if (!host || host.length > 0) return;
      void import('./ffn-card').then((m) => {
        if (host.length === 0) host.createComponent(m.FfnCard);
      });
    });
  }
}
