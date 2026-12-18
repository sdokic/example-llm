import { ChangeDetectionStrategy, Component, computed, effect, inject, signal } from '@angular/core';
import { Modification } from '../api/models';
import { formatValue } from '../color';
import { ModelStore, modificationKey } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { probabilityRow } from './compare';
import { InfoTip } from '../info-tip/info-tip';
import { ProbabilityCompare } from './probability-compare';

function parse(event: Event): number | null {
  const raw = (event.target as HTMLInputElement).value.trim();
  if (raw === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

/** Section: change the model a little (head off, one weight, one character) and compare the probabilities. */
@Component({
  selector: 'app-experiments',
  imports: [ProbabilityCompare, InfoTip],
  templateUrl: './experiments.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Experiments {
  protected readonly store = inject(ModelStore);
  protected readonly label = tokenLabel;
  protected readonly format = formatValue;
  protected readonly key = modificationKey;

  // Weight editor
  protected readonly tensor = signal('');
  protected readonly index = signal<number | null>(null);
  protected readonly value = signal<number | null>(null);
  // Swap editor
  protected readonly position = signal<number | null>(null);
  protected readonly character = signal('');

  protected readonly heads = computed(() =>
    Array.from({ length: this.store.model()?.config.heads ?? 0 }, (_, i) => i),
  );

  protected readonly selectedInfo = computed(() =>
    this.store.model()?.parameters.find((p) => p.name === this.tensor()) ?? null,
  );

  /** The loaded value at the chosen place, shown so the user knows what they are changing. */
  protected readonly currentValue = computed<number | null>(() => {
    const flat = this.store.flat();
    const index = this.index();
    const t = flat?.tensors.find((x) => x.name === this.tensor());
    const info = this.selectedInfo();
    if (!flat || !t || !info || index === null || !Number.isInteger(index)) return null;
    return index >= 0 && index < info.count ? flat.values[t.offset + index] : null;
  });

  protected readonly maxModifications = computed(
    () => this.store.model()?.capabilities.experiment.maxModifications ?? 0,
  );
  protected readonly atLimit = computed(() => this.store.modifications().length >= this.maxModifications());
  protected readonly limitProblem = computed(() =>
    this.maxModifications() === 0
      ? 'The model limits are not loaded. Reload the page.'
      : `At most ${this.maxModifications()} changes can be active. Remove one first.`,
  );

  /** True when adding this would be a new change beyond the limit (replacing the same target is always allowed). */
  private overLimit(mod: Modification): boolean {
    const key = modificationKey(mod);
    return this.atLimit() && !this.store.modifications().some((m) => modificationKey(m) === key);
  }

  protected readonly weightProblem = computed<string | null>(() => {
    const info = this.selectedInfo();
    const index = this.index();
    if (!info) return 'Choose a tensor.';
    if (index === null || !Number.isInteger(index) || index < 0 || index >= info.count) {
      return `Index must be a whole number from 0 to ${info.count - 1}.`;
    }
    if (this.value() === null) return 'Enter a new value.';
    if (this.overLimit({ kind: 'editWeight', tensor: this.tensor(), index, value: this.value() as number })) {
      return this.limitProblem();
    }
    return null;
  });

  protected readonly swapProblem = computed<string | null>(() => {
    const length = this.store.text().length;
    const position = this.position();
    if (position === null || !Number.isInteger(position) || position < 0 || position >= length) {
      return `Position must be a whole number from 0 to ${length - 1}.`;
    }
    if (this.character() === '') return 'Choose a character.';
    if (this.overLimit({ kind: 'swapToken', position, character: this.character() })) return this.limitProblem();
    return null;
  });

  /** Baseline and modified probabilities for the selected position, straight from the API response. */
  protected readonly rows = computed(() => {
    const result = this.store.experiment();
    const model = this.store.model();
    if (!result || !model) return null;
    const n = model.vocabulary.length;
    const base = probabilityRow(result.baseline, this.store.position(), n);
    const mod = probabilityRow(result.modified, this.store.position(), n);
    return base && mod ? { base, mod } : null;
  });

  constructor() {
    // Clicking a cell in the parameter map fills the weight editor.
    effect(() => {
      const target = this.store.editTarget();
      if (target) {
        this.tensor.set(target.tensor);
        this.index.set(target.index);
      }
    });
  }

  protected issues(m: Modification): readonly string[] {
    return this.store.experimentIssues()[modificationKey(m)] ?? [];
  }

  /** A new head switch is not possible at the limit. Switching one back on is always possible. */
  protected headLocked(head: number): boolean {
    return this.atLimit() && !this.isAblated(head);
  }

  protected isAblated(head: number): boolean {
    return this.store.ablatedHeads().has(head);
  }

  protected toggleHead(head: number): void {
    const list = this.store.modifications();
    const at = list.findIndex((m) => m.kind === 'ablateHead' && m.head === head);
    if (at >= 0) void this.store.removeModification(at);
    else void this.store.addModification({ kind: 'ablateHead', head });
  }

  protected addWeight(): void {
    if (this.weightProblem()) return;
    void this.store.addModification({
      kind: 'editWeight',
      tensor: this.tensor(),
      index: this.index() as number,
      value: this.value() as number,
    });
  }

  protected addSwap(): void {
    if (this.swapProblem()) return;
    void this.store.addModification({
      kind: 'swapToken',
      position: this.position() as number,
      character: this.character(),
    });
  }

  protected describe(m: Modification): string {
    switch (m.kind) {
      case 'ablateHead':
        return `Head ${m.head} switched off`;
      case 'editWeight':
        return `${m.tensor}[ ${m.index} ] set to ${m.value}`;
      case 'swapToken': {
        const original = this.store.text()[m.position] ?? '?';
        return `Position ${m.position}: '${tokenLabel(original)}' replaced by '${tokenLabel(m.character)}'`;
      }
    }
  }

  protected selectTensor(event: Event): void {
    this.tensor.set((event.target as HTMLSelectElement).value);
  }

  protected setIndex(event: Event): void {
    this.index.set(parse(event));
  }

  protected setValue(event: Event): void {
    this.value.set(parse(event));
  }

  protected setPosition(event: Event): void {
    this.position.set(parse(event));
  }

  protected setCharacter(event: Event): void {
    this.character.set((event.target as HTMLSelectElement).value);
  }
}
