import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { TokenDetailStore } from './token-detail.store';
import { visibleSpaces } from './token-format';
import { VocabularyStore } from './vocabulary.store';

@Component({
  selector: 'app-vocabulary-table',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="row g-2 align-items-end mb-2">
      <div class="col-12 col-md-6">
        <label for="vocab-search" class="form-label mb-1">Search by text or exact id</label>
        <input
          id="vocab-search"
          class="form-control"
          type="search"
          [value]="store.query()"
          [disabled]="!models.ready()"
          (input)="store.setQuery($any($event.target).value)"
        />
      </div>
      <form class="col-8 col-md-4" (submit)="goto($event)">
        <label for="vocab-goto" class="form-label mb-1">Go to id</label>
        <div class="input-group">
          <input
            id="vocab-goto"
            class="form-control"
            type="text"
            inputmode="numeric"
            [value]="gotoText()"
            [disabled]="!models.ready()"
            [attr.aria-invalid]="store.gotoError() ? 'true' : null"
            aria-describedby="vocab-goto-error"
            (input)="gotoText.set($any($event.target).value)"
          />
          <button type="submit" class="btn btn-outline-secondary" [disabled]="!models.ready()">Go</button>
        </div>
      </form>
    </div>
    @if (store.gotoError(); as e) {
      <div id="vocab-goto-error" class="text-danger-emphasis small mb-2" data-testid="goto-error">{{ e }}</div>
    }

    <p class="small text-body-secondary mb-2" role="status" data-testid="vocab-count">
      @if (store.page(); as p) {
        @if (store.query() === '') {
          {{ p.total.toLocaleString('en-US') }} tokens
        } @else {
          {{ p.total.toLocaleString('en-US') }} match{{ p.total === 1 ? '' : 'es' }} for "{{ store.query() }}"
        }
        @if (store.loading()) {
          (updating…)
        }
      } @else if (store.loading()) {
        Loading…
      }
    </p>

    @if (store.error(); as e) {
      <div class="alert alert-warning" role="alert" data-testid="vocab-error">
        {{ e }} <button type="button" class="btn btn-sm btn-primary ms-2" (click)="store.retry()">Retry</button>
      </div>
    }

    @if (store.page(); as p) {
      <div class="table-responsive">
        <table class="table table-sm align-middle" data-testid="vocab-table">
          <caption class="visually-hidden">
            Vocabulary, page {{ store.pageNumber() }} of {{ store.pageCount() }}
          </caption>
          <thead>
            <tr>
              <th scope="col">Id</th>
              <th scope="col">Text</th>
              <th scope="col">Bytes</th>
              <th scope="col">Made from</th>
              <th scope="col"><span class="visually-hidden">Action</span></th>
            </tr>
          </thead>
          <tbody>
            @for (item of p.items; track item.id) {
              <tr [class.table-active]="detail.selectedId() === item.id">
                <td>{{ item.id }}</td>
                <td>
                  <code>{{ visible(item.display) }}</code>
                  @if (item.isEnd) {
                    <span class="badge text-bg-secondary ms-1">END</span>
                  }
                </td>
                <td>{{ item.byteLength }}</td>
                <td>
                  @if (item.left !== null && item.right !== null) {
                    {{ item.left }} + {{ item.right }}
                  } @else {
                    <span class="text-body-secondary">{{ item.kind === 'end' ? 'special' : 'base byte' }}</span>
                  }
                </td>
                <td>
                  <button
                    type="button"
                    class="btn btn-outline-secondary btn-sm"
                    [attr.aria-label]="'Select token ' + item.id"
                    [attr.aria-pressed]="detail.selectedId() === item.id"
                    (click)="detail.select(item, 'vocabulary')"
                  >
                    Select
                  </button>
                </td>
              </tr>
            }
          </tbody>
        </table>
      </div>
      <nav class="d-flex align-items-center gap-2" aria-label="Vocabulary pages">
        <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="!store.hasPrevious()" (click)="store.previous()">
          Previous
        </button>
        <span class="small" data-testid="vocab-page">Page {{ store.pageNumber() }} of {{ store.pageCount() }}</span>
        <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="!store.hasNext()" (click)="store.next()">
          Next
        </button>
      </nav>
    }
  `,
})
export class VocabularyTable {
  protected readonly store = inject(VocabularyStore);
  protected readonly detail = inject(TokenDetailStore);
  protected readonly models = inject(ModelStore);
  protected readonly gotoText = signal('');
  protected readonly visible = visibleSpaces;

  protected goto(event: Event): void {
    event.preventDefault();
    this.store.gotoId(this.gotoText());
  }
}
