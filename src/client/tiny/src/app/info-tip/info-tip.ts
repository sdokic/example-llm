import { ChangeDetectionStrategy, Component, ElementRef, inject, input, signal } from '@angular/core';

let nextId = 0;

/**
 * An info icon button that opens a short explanation on click. The text is the projected content.
 * The popup sits above the icon and is as wide as the nearest positioned ancestor (give the field's
 * column `position-relative`), so it wraps onto several lines instead of covering its neighbours.
 * It closes on a second click, a click elsewhere or Escape.
 */
@Component({
  selector: 'app-info-tip',
  template: `
    <button
      type="button"
      class="btn btn-link btn-sm info-tip-btn p-0"
      [attr.aria-label]="'About: ' + label()"
      [attr.aria-controls]="id"
      [attr.aria-expanded]="open()"
      (click)="open.set(!open())"
    >
      <i class="bi bi-info-circle" aria-hidden="true"></i>
    </button>
    @if (open()) {
      <div [id]="id" role="note" class="info-tip-pop small" [class.end]="align() === 'end'"><ng-content /></div>
    }
  `,
  styles: `
    .info-tip-btn {
      line-height: 1;
      color: var(--bs-secondary-color);
    }
    .info-tip-btn:hover,
    .info-tip-btn[aria-expanded='true'] {
      color: var(--bs-body-color);
    }
    .info-tip-pop {
      position: absolute;
      left: 0;
      right: 0;
      min-width: min(14rem, 90vw);
      bottom: 100%;
      z-index: 20;
      margin-bottom: 0.25rem;
      padding: 0.5rem 0.625rem;
      background: var(--bs-body-bg);
      color: var(--llm-highlight);
      border: 1px solid var(--bs-border-color);
      border-radius: var(--bs-border-radius);
      box-shadow: var(--bs-box-shadow);
    }
    .info-tip-pop.end {
      left: auto;
    }
  `,
  host: {
    '(document:click)': 'onDocumentClick($event)',
    '(document:keydown.escape)': 'open.set(false)',
  },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class InfoTip {
  /** Name of the input this explains; used for the button's accessible name. */
  readonly label = input.required<string>();
  /** 'end' anchors the popup to the right edge of the column, for fields near the right side of the page. */
  readonly align = input<'start' | 'end'>('start');
  protected readonly id = `info-tip-${nextId++}`;
  protected readonly open = signal(false);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  protected onDocumentClick(event: Event): void {
    if (this.open() && !this.host.nativeElement.contains(event.target as Node)) this.open.set(false);
  }
}
