import { ChangeDetectionStrategy, Component, computed, input, signal } from '@angular/core';

/** The honest statements from the API. The first one is always visible; the rest can be collapsed. */
@Component({
  selector: 'app-notices',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @if (first(); as head) {
      <aside class="notices alert alert-secondary py-2 mb-3" aria-label="About this model">
        <p class="mb-0 notice-first">{{ head }}</p>
        @if (rest().length > 0) {
          <button
            type="button"
            class="btn btn-link btn-sm p-0 mt-1"
            [attr.aria-expanded]="open()"
            aria-controls="more-notices"
            (click)="open.set(!open())"
          >
            {{ open() ? 'Hide the other notices' : 'Show the other notices (' + rest().length + ')' }}
          </button>
          @if (open()) {
            <ul id="more-notices" class="mb-0 mt-1 ps-3 small">
              @for (n of rest(); track $index) {
                <li>{{ n }}</li>
              }
            </ul>
          }
        }
      </aside>
    }
  `,
})
export class Notices {
  readonly notices = input.required<string[]>();
  protected readonly open = signal(true);
  protected readonly first = computed(() => this.notices()[0] ?? null);
  protected readonly rest = computed(() => this.notices().slice(1));
}
