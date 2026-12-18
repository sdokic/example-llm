import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { formatValue } from '../color';
import { ModelStore } from '../state/model.store';
import { dims } from './layout';
import { ParamCanvas } from './param-canvas';
import { ParamTarget, ParamValues } from './param-values';
import { countOf } from './lookup';

/** Section: the parameter map plus a table fallback with exact counts and values. */
@Component({
  selector: 'app-param-map',
  imports: [ParamCanvas, ParamValues],
  templateUrl: './param-map.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ParamMap {
  protected readonly store = inject(ModelStore);
  protected readonly format = formatValue;

  /** True in Experiments: cells are offered as weight-editor picks, with a way back to the editor. */
  readonly pick = input(false);
  /** The user asked to go to the weight editor with the selected cell. */
  readonly editRequest = output<void>();

  private readonly values = viewChild(ParamValues);
  protected readonly valuesOpen = signal(false);
  /** Said when the committed parameter had to be dropped because its tensor is gone. */
  protected readonly dropped = signal<string | null>(null);

  constructor() {
    // The committed target must name a tensor and index that exist in the loaded data.
    effect(() => {
      const target = this.store.editTarget();
      const flat = this.store.flat();
      if (!target || !flat) return;
      const t = flat.tensors.find((x) => x.name === target.tensor);
      if (!t || !Number.isInteger(target.index) || target.index < 0 || target.index >= countOf(t.shape)) {
        this.store.editTarget.set(null);
        this.dropped.set(`The selected parameter ${target.tensor}[ ${target.index} ] no longer exists.`);
      }
    });
  }

  /** The one selection path: canvas, numeric rows and direct lookup all end here. Never moves DOM focus. */
  protected choose(target: ParamTarget): void {
    const t = this.store.flat()?.tensors.find((x) => x.name === target.tensor);
    if (!t || !Number.isInteger(target.index) || target.index < 0 || target.index >= countOf(t.shape)) return;
    this.dropped.set(null);
    this.store.editTarget.set({ tensor: target.tensor, index: target.index });
    if (this.valuesOpen()) this.values()?.reveal(target);
  }

  protected onValuesToggle(event: Event): void {
    this.valuesOpen.set((event.target as HTMLDetailsElement).open);
  }

  /** Rows of the selected tensor, for the value table. */
  protected readonly selectedRows = computed(() => {
    const name = this.store.selectedTensor();
    const flat = this.store.flat();
    const t = flat?.tensors.find((x) => x.name === name);
    if (!flat || !t) return null;
    const { rows, cols } = dims(t.shape);
    return Array.from({ length: rows }, (_, r) =>
      Array.from({ length: cols }, (_, c) => flat.values[t.offset + r * cols + c]),
    );
  });

  /** Number of values of a tensor that an active experiment changes. */
  protected editedCount(name: string): number {
    return this.store.modifications().filter((m) => m.kind === 'editWeight' && m.tensor === name).length;
  }

  protected toggle(name: string): void {
    this.store.selectedTensor.update((current) => (current === name ? null : name));
  }
}
