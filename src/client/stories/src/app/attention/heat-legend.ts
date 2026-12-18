import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { ThemeService } from '../shell/theme.service';
import { HEAT_STEPS, HEAT_THRESHOLDS, heatColor, maskColors } from './heatmap';

/** The colour scale (weight 0 to 1) and the marking of the cells a word cannot look at. */
@Component({
  selector: 'app-heat-legend',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .swatch {
      display: inline-block;
      width: 1.6rem;
      height: 1rem;
      border: 1px solid var(--st-prompt-border);
      vertical-align: middle;
    }
    .masked {
      background-image: repeating-linear-gradient(45deg, var(--line) 0 1px, transparent 1px 5px);
    }
    @media (forced-colors: active) {
      .swatch {
        border-color: CanvasText;
        forced-color-adjust: none;
      }
    }
  `,
  template: `
    <div class="small mb-2" data-testid="legend" aria-label="Legend">
      <span class="me-1">weight 0</span>
      @for (s of steps(); track s.step) {
        <span class="swatch" [style.background]="s.color" aria-hidden="true"></span>
      }
      <span class="ms-1 me-3">1 (darker means more attention in the light theme, lighter in the dark theme)</span>
      <span class="swatch masked" [style.background-color]="mask().fill" [style.--line]="mask().line" aria-hidden="true"></span>
      <span class="ms-1" data-testid="legend-masked">hatched: cannot look ahead</span>
    </div>
    <p class="small text-body-secondary mb-2">
      The scale steps at weights {{ thresholds }}, so small weights stay visible. The outlined staircase is the diagonal:
      a word attending to itself.
    </p>
  `,
})
export class HeatLegend {
  private readonly theme = inject(ThemeService);
  protected readonly thresholds = HEAT_THRESHOLDS.join(', ');
  protected readonly mask = computed(() => maskColors(this.theme.theme()));
  protected readonly steps = computed(() =>
    Array.from({ length: HEAT_STEPS }, (_, step) => ({ step, color: heatColor(step, this.theme.theme()) })),
  );
}
