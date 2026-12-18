import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { CHECK_TOLERANCE, ScoreExplanation, fmt, fmtShort } from './score-explanation';
import { MathComponent } from '../math/math';

/** Presentational panel: renders one ScoreExplanation. All numbers come from the input. */
@Component({
  selector: 'app-score-explanation',
  imports: [MathComponent],
  templateUrl: './score-explanation-panel.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ScoreExplanationPanel {
  readonly explanation = input<ScoreExplanation | null>(null);
  readonly labels = input<readonly string[]>([]);

  protected readonly tolerance = CHECK_TOLERANCE;
  protected readonly f = fmt;
  protected readonly short = fmtShort;
  /** Sum of the weights shown in the table (each exp / sum), so the reader can see that they add up to 1. */
  protected weightSum(exps: readonly number[], sum: number): number {
    return exps.reduce((a, x) => a + x / sum, 0);
  }
  protected readonly scoreFormula = computed(() => {
    const e = this.explanation();
    if (!e || e.masked) return '';
    return String.raw`S_h = \frac{Q_h K_h^{T}}{\sqrt{${e.headSize}}} = \frac{Q_h K_h^{T}}{${fmtShort(e.divisor)}}`;
  });

  protected readonly rowLabel = computed(() => this.labels()[this.explanation()?.row ?? 0] ?? '');
  protected readonly colLabel = computed(() => this.labels()[this.explanation()?.col ?? 0] ?? '');
  protected readonly qList = computed(() => this.explanation()?.terms.map((t) => fmt(t.q)).join(', ') ?? '');
  protected readonly kList = computed(() => this.explanation()?.terms.map((t) => fmt(t.k)).join(', ') ?? '');

  /** One short sentence for screen readers; changes only when the selection or result changes. */
  protected readonly live = computed(() => {
    const e = this.explanation();
    if (!e) return '';
    const who = `Head ${e.head}, ${this.rowLabel()}${e.row} looking at ${this.colLabel()}${e.col}`;
    return e.masked ? `${who}: masked, a later position.` : `${who}: score ${fmt(e.scaled)}.`;
  });
}
