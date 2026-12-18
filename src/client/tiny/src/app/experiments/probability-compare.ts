
import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { intensity, maxAbs } from '../color';
import { compareRows, signed, topToken } from './compare';

/** Baseline and modified probabilities side by side, with the difference per token. Presentational. */
@Component({
   selector: 'app-probability-compare',
   templateUrl: './probability-compare.html',
   changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ProbabilityCompare {
   readonly baseline = input.required<readonly number[]>();
   readonly modified = input.required<readonly number[]>();
   readonly vocabulary = input.required<readonly string[]>();
   readonly position = input.required<number>();

   protected readonly signed = signed;
   protected readonly rows = computed(() => {
      const rows = compareRows(this.baseline(), this.modified(), this.vocabulary());
      const max = maxAbs([...this.baseline(), ...this.modified()]);
      return rows.map((r) => ({
         ...r,
         baselinePercent: 100 * intensity(r.baseline, max),
         modifiedPercent: 100 * intensity(r.modified, max),
      }));
   });
   protected readonly baselineTop = computed(() => topToken(this.baseline(), this.vocabulary()));
   protected readonly modifiedTop = computed(() => topToken(this.modified(), this.vocabulary()));
}
