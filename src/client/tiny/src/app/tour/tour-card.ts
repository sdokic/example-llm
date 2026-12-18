import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  effect,
  inject,
  viewChild,
} from '@angular/core';
import { TourService } from './tour.service';

/** The step card of the guided tour. A labelled region, not a dialog: the rest of the page stays usable. */
@Component({
  selector: 'app-tour-card',
  templateUrl: './tour-card.html',
  host: { '(document:keydown.escape)': 'onEscape()' },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TourCard {
  protected readonly tour = inject(TourService);
  private readonly heading = viewChild<ElementRef<HTMLElement>>('heading');
  private wasShown = false;

  constructor() {
    // Focus moves to the step heading when the first step appears, not at every step.
    effect(() => {
      const shown = this.tour.active() && !this.tour.starting() && this.tour.context() !== null;
      const heading = this.heading();
      if (!shown) this.wasShown = false;
      else if (heading && !this.wasShown) {
        this.wasShown = true;
        heading.nativeElement.focus({ preventScroll: true });
      }
    });
  }

  protected onEscape(): void {
    if (this.tour.active()) void this.tour.close('skipped');
  }
}
