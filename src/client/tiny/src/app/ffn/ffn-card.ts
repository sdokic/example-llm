import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { FfnDiagram } from './ffn-diagram';
import { explainNeuron, explainOutput } from './ffn-explanation';
import { networkLayout } from './ffn-network';
import { PLOT, curveLayout } from './gelu-curve';

export type FfnLayer = 'hidden' | 'out';

/** Card of the Feed-forward stage: select a hidden neuron or an output dimension to see how it was made. */
@Component({
  selector: 'app-ffn-card',
  imports: [FfnDiagram, MathComponent],
  host: { '(document:keydown.escape)': 'selected.set(null)' },
  templateUrl: './ffn-card.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .ffn-value { min-width: 4.5rem; }
    .ffn-value[aria-pressed='true'] { font-weight: 700; text-decoration: underline; outline: 2px solid var(--bs-body-color); }
    svg { max-width: 420px; width: 100%; height: auto; }
    .axis { stroke: var(--bs-border-color); }
    .curve { fill: none; stroke: var(--bs-primary); stroke-width: 2; }
    .other { fill: var(--bs-secondary-color); }
    .chosen { fill: none; stroke: var(--bs-body-color); stroke-width: 2.5; }
  `,
})
export class FfnCard {
  protected readonly store = inject(ModelStore);
  protected readonly plot = PLOT;
  protected readonly tolerance = CHECK_TOLERANCE;
  protected readonly geluFormula = String.raw`\mathrm{GELU}(x) = \tfrac{x}{2}\left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715\,x^3)\right)\right)`;

  protected readonly dModel = computed(() => this.store.model()?.config.dModel ?? 0);
  protected readonly hidden = computed(() => this.store.model()?.config.feedForward ?? 0);
  protected readonly character = computed(() => {
    const text = this.store.forward()?.tokenTexts[this.store.position()];
    return text === undefined ? '' : tokenLabel(text);
  });

  private row(name: string, size: number): readonly number[] {
    const values = this.store.forward()?.trace.find((t) => t.name === name)?.values ?? [];
    const start = this.store.position() * size;
    const row = values.slice(start, start + size);
    return row.length === size ? row : [];
  }
  protected readonly pre = computed(() => this.row('block0.ffn.pre', this.hidden()));
  protected readonly act = computed(() => this.row('block0.ffn.act', this.hidden()));
  protected readonly out = computed(() => this.row('block0.ffn.out', this.dModel()));

  protected readonly network = computed(() =>
    networkLayout(
      this.store.forward()?.trace ?? [],
      this.store.weights()?.tensors ?? [],
      this.dModel(),
      this.hidden(),
      this.store.position(),
    ),
  );

  protected readonly selected = signal<{ layer: FfnLayer; index: number } | null>(null);
  /** The one button of each group that is in the tab order. */
  private readonly focused = signal<Record<FfnLayer, number>>({ hidden: 0, out: 0 });

  protected readonly neuron = computed(() => {
    const s = this.selected();
    const forward = this.store.forward();
    if (s?.layer !== 'hidden' || !forward) return null;
    const weights = this.store.weights()?.tensors ?? [];
    return explainNeuron(forward.trace, weights, this.dModel(), this.hidden(), this.store.position(), s.index);
  });

  protected readonly explanation = computed(() => {
    const s = this.selected();
    const forward = this.store.forward();
    if (!s || !forward) return null;
    if (s.layer === 'hidden') return this.neuron();
    const weights = this.store.weights()?.tensors ?? [];
    return explainOutput(forward.trace, weights, this.dModel(), this.hidden(), this.store.position(), s.index);
  });

  protected readonly names = computed(() =>
    this.selected()?.layer === 'out'
      ? { input: 'block0.ffn.act', source: 'block0.ffn.act', w: 'block0.ffn.w2', b: 'block0.ffn.b2', weight: 'W2' }
      : { input: 'block0.ln2', source: 'block0.ln2', w: 'block0.ffn.w1', b: 'block0.ffn.b1', weight: 'W1' },
  );

  protected readonly formula = computed(() => {
    const s = this.selected();
    if (!s) return '';
    const p = this.store.position();
    const idx = String.raw`\textcolor{orange}{${s.index}}`;
    const [result, input, w, b, size] =
      s.layer === 'hidden'
        ? ['block0.ffn.pre', 'block0.ln2', 'W1', 'b1', this.dModel()]
        : ['block0.ffn.out', 'block0.ffn.act', 'W2', 'b2', this.hidden()];
    return String.raw`\mathrm{${result}}[~${p}~][~${idx}~] = \sum_{i=0}^{${Number(size) - 1}} \mathrm{${input}}[~${p}~][~i~] \times \mathrm{${w}}[~i~][~${idx}~] + \mathrm{${b}}[~${idx}~]`;
  });

  protected readonly curve = computed(() => curveLayout(this.pre(), this.act()));

  protected readonly fullPrecision = signal(false);
  protected f(value: number): string {
    return this.fullPrecision() ? String(value).replace('-', '−') : fmt(value);
  }

  protected isSelected(layer: FfnLayer, index: number): boolean {
    const s = this.selected();
    return s?.layer === layer && s.index === index;
  }

  protected tabStop(layer: FfnLayer, index: number): number {
    return this.focused()[layer] === index ? 0 : -1;
  }

  protected select(layer: FfnLayer, index: number): void {
    this.focused.update((f) => ({ ...f, [layer]: index }));
    this.selected.set(this.isSelected(layer, index) ? null : { layer, index });
  }

  /** Enter and Space activate the button natively; only movement is handled here. */
  protected onKey(event: KeyboardEvent, layer: FfnLayer, index: number): void {
    const last = (layer === 'hidden' ? this.hidden() : this.dModel()) - 1;
    const moves: Record<string, number> = {
      ArrowLeft: Math.max(0, index - 1),
      ArrowRight: Math.min(last, index + 1),
      Home: 0,
      End: last,
    };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    this.focused.update((f) => ({ ...f, [layer]: next }));
    (event.currentTarget as HTMLElement).parentElement
      ?.querySelectorAll<HTMLElement>('button')
      [next]?.focus();
  }
}
