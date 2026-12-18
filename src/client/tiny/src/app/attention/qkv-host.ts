import { ChangeDetectionStrategy, Component, ViewContainerRef, effect, viewChild } from '@angular/core';

/** Loads the Q, K, V card on demand so it does not grow the initial bundle. */
@Component({
  selector: 'app-qkv-host',
  template: '<ng-container #host />',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class QkvHost {
  private readonly host = viewChild('host', { read: ViewContainerRef });

  constructor() {
    effect(() => {
      const host = this.host();
      if (!host || host.length > 0) return;
      void import('./qkv-matrices').then((m) => {
        if (host.length === 0) host.createComponent(m.QkvMatrices);
      });
    });
  }
}
