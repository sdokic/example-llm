import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { API_ADDRESS, ModelStore, START_API_COMMAND } from '../state/model.store';

/** Loading, unreachable and unavailable states with the commands that fix them. Nothing when ready. */
@Component({
  selector: 'app-availability',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @switch (store.availability()) {
      @case ('loading') {
        <div class="alert alert-info" role="status">Checking the stories API…</div>
      }
      @case ('unreachable') {
        <div class="alert alert-warning" role="alert">
          <h2 class="h5">The stories API does not answer</h2>
          <p>
            The app expects it at <code>{{ address }}</code
            >. Start it from the repository root:
          </p>
          <pre class="command mb-2"><code>{{ startCommand }}</code></pre>
          @if (store.errorMessage(); as detail) {
            <p class="small mb-2">{{ detail }}</p>
          }
          <button type="button" class="btn btn-primary btn-sm" (click)="store.load()">Retry</button>
        </div>
      }
      @case ('unavailable') {
        <div class="alert alert-warning" role="alert">
          <h2 class="h5">The API is running but has no usable model</h2>
          @if (store.errorMessage(); as detail) {
            <p>{{ detail }}</p>
          }
          @if (store.problems().length > 0) {
            <ul>
              @for (p of store.problems(); track p.code) {
                <li>
                  {{ p.message }} <code>{{ p.code }}</code>
                </li>
              }
            </ul>
          }
          @if (store.howToFix().length > 0) {
            <p class="mb-1">To fix it, run:</p>
            @for (c of store.howToFix(); track $index) {
              <pre class="command mb-2"><code>{{ c }}</code></pre>
            }
          }
          <button type="button" class="btn btn-primary btn-sm" (click)="store.load()">Retry</button>
        </div>
      }
    }
  `,
})
export class Availability {
  protected readonly store = inject(ModelStore);
  protected readonly address = API_ADDRESS;
  protected readonly startCommand = START_API_COMMAND;
}
