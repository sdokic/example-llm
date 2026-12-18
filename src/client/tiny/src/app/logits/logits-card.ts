import { ChangeDetectionStrategy, Component, computed, inject, input, signal } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { LAYER_NORM_EPSILON, explainFinalNorm, explainLogit, positionRow, topRanks } from './logits-explanation';

export type LogitsGroup = 'norm' | 'logit';
export type LogitsPart = LogitsGroup;

const RANK_NAMES = ['1st', '2nd', '3rd'];

/** Card of the LayerNorm 3 stage (`part` norm) or the Logits stage (`part` logit): select a value of ln_f or a character to see how it was made. */
@Component({
  selector: 'app-logits-card',
  imports: [MathComponent],
  templateUrl: './logits-card.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .logit-value { min-width: 4.5rem; }
    .logit-value[aria-pressed='true'] { font-weight: 700; text-decoration: underline; outline: 2px solid var(--bs-body-color); }
  `,
})
export class LogitsCard {
  protected readonly store = inject(ModelStore);
  readonly part = input<LogitsPart>('norm');
  protected readonly tolerance = CHECK_TOLERANCE;
  protected readonly epsilon = LAYER_NORM_EPSILON;

  protected readonly dModel = computed(() => this.store.model()?.config.dModel ?? 0);
  protected readonly characters = computed(() => (this.store.model()?.vocabulary ?? []).map(tokenLabel));
  protected readonly character = computed(() => {
    const text = this.store.forward()?.tokenTexts[this.store.position()];
    return text === undefined ? '' : tokenLabel(text);
  });

  private row(name: string, size: number): readonly number[] {
    return positionRow(this.store.forward()?.trace ?? [], name, size, this.store.position()) ?? [];
  }
  protected readonly before = computed(() => this.row('block0.resid2', this.dModel()));
  protected readonly normed = computed(() => this.row('ln_f', this.dModel()));
  protected readonly logits = computed(() => this.row('logits', this.characters().length));
  private readonly ranks = computed(() => topRanks(this.logits()));

  protected rank(index: number): string {
    const rank = this.ranks().get(index);
    return rank === undefined ? '' : RANK_NAMES[rank - 1];
  }

  protected readonly selected = signal<{ group: LogitsGroup; index: number } | null>(null);
  /** The one button of each group that is in the tab order. */
  private readonly focused = signal<Record<LogitsGroup, number>>({ norm: 0, logit: 0 });

  protected readonly norm = computed(() => {
    const s = this.selected();
    const forward = this.store.forward();
    if (s?.group !== 'norm' || !forward) return null;
    const weights = this.store.weights()?.tensors ?? [];
    return explainFinalNorm(forward.trace, weights, this.dModel(), this.store.position(), s.index);
  });

  protected readonly logit = computed(() => {
    const s = this.selected();
    const forward = this.store.forward();
    if (s?.group !== 'logit' || !forward) return null;
    const weights = this.store.weights()?.tensors ?? [];
    const size = this.characters().length;
    return explainLogit(forward.trace, weights, this.dModel(), size, this.store.position(), s.index);
  });

  protected readonly formula = computed(() => {
    const s = this.selected();
    if (!s) return '';
    const p = this.store.position();
    const idx = String.raw`\textcolor{orange}{${s.index}}`;
    return s.group === 'norm'
      ? String.raw`\mathrm{ln\_f}[~${p}~][~${idx}~] = \frac{x[~${idx}~] - \mu}{\sqrt{\sigma^2 + \epsilon}} \times \mathrm{gain}[~${idx}~] + \mathrm{bias}[~${idx}~]`
      : String.raw`\mathrm{logit}[~${p}~][~${idx}~] = \sum_{d=0}^{${this.dModel() - 1}} \mathrm{ln\_f}[~${p}~][~d~] \times \mathrm{tok\_emb}[~${idx}~][~d~]`;
  });

  protected readonly fullPrecision = signal(false);
  protected f(value: number): string {
    return this.fullPrecision() ? String(value).replace('-', '−') : fmt(value);
  }

  protected isSelected(group: LogitsGroup, index: number): boolean {
    const s = this.selected();
    return s?.group === group && s.index === index;
  }

  protected tabStop(group: LogitsGroup, index: number): number {
    return this.focused()[group] === index ? 0 : -1;
  }

  protected select(group: LogitsGroup, index: number): void {
    this.focused.update((f) => ({ ...f, [group]: index }));
    this.selected.set({ group, index });
  }

  /** Enter and Space activate the button natively; only movement is handled here. */
  protected onKey(event: KeyboardEvent, group: LogitsGroup, index: number): void {
    const last = (group === 'norm' ? this.dModel() : this.characters().length) - 1;
    const moves: Record<string, number> = {
      ArrowLeft: Math.max(0, index - 1),
      ArrowRight: Math.min(last, index + 1),
      Home: 0,
      End: last,
    };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    this.focused.update((f) => ({ ...f, [group]: next }));
    (event.currentTarget as HTMLElement).parentElement
      ?.querySelectorAll<HTMLElement>('button')
      [next]?.focus();
  }
}
