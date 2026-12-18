import { afterNextRender, ChangeDetectionStrategy, Component, computed, effect, ElementRef, inject, Injector, signal } from '@angular/core';
import { AttentionJump, ProjectionJump } from './attention-jump';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { attentionExample } from './attention-example';
import { CHECK_TOLERANCE, fmt } from './score-explanation';

/** Worked example for the selected reading position: softmax, head output, concatenation and projection. */
@Component({
  selector: 'app-attention-example',
  imports: [MathComponent],
  templateUrl: './attention-example-panel.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AttentionExamplePanel {
  private readonly store = inject(ModelStore);
  private readonly jump = inject(AttentionJump);
  private readonly element = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);
  protected readonly origin = signal<ProjectionJump | null>(null);
  protected readonly atAttention = computed(() => this.store.stage().id === 'attention');

  constructor() {
    effect(() => {
      const request = this.jump.request();
      if (!request || !this.example() || !this.atAttention()) return;
      this.origin.set(request);
      if (request.tensor === 'block0.attn.out') this.chosen.set(request.dimension);
      this.jump.request.set(null);
      afterNextRender(() => {
        if (this.origin() !== request || !this.atAttention()) return;
        const target = this.element.nativeElement.querySelector<HTMLElement>(this.targetSelector(request));
        target?.focus({ preventScroll: true });
        target?.scrollIntoView({ block: 'center', behavior: this.scrollBehavior() });
      }, { injector: this.injector });
    });
  }

  /** Where the clicked value is calculated: concatenated vector, softmax row or projection output. */
  private targetSelector(request: ProjectionJump): string {
    if (request.tensor === 'block0.attn.concat') return `[data-projection-input="${request.dimension}"]`;
    if (request.tensor === 'block0.attn.out') return `[data-projection-output="${request.dimension}"]`;
    const head = request.tensor === 'block0.attn.head0.weights' ? 0 : 1;
    return `[data-softmax-weight="${head}-${request.dimension}"]`;
  }

  /** True when this head output value, or this softmax weight, is the one the user clicked. */
  protected isOrigin(kind: 'out' | 'weight', head: number, index: number): boolean {
    const o = this.origin();
    if (!o) return false;
    if (kind === 'out') {
      const size = this.store.model()?.config.headSize ?? 1;
      return o.tensor === 'block0.attn.concat' && o.dimension === head * size + index;
    }
    return o.tensor === `block0.attn.head${head}.weights` && o.dimension === index;
  }

  private scrollBehavior(): ScrollBehavior {
    return matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
  }

  protected backToStage(): void {
    const origin = this.origin();
    if (!origin || !this.atAttention()) return;
    const target = this.element.nativeElement.ownerDocument.querySelector<HTMLElement>(
      `[data-projection-source="${origin.tensor}"] button[data-index="${origin.dimension}"]`,
    );
    target?.focus({ preventScroll: true });
    target?.scrollIntoView({ block: 'center', behavior: this.scrollBehavior() });
  }

  protected readonly tolerance = CHECK_TOLERANCE;
  /** Sum of the weights shown in a head's table, so the reader can see that they add up to 1. */
  protected weightSum(positions: readonly { readonly weight: number }[]): number {
    return positions.reduce((a, p) => a + p.weight, 0);
  }
  protected readonly fullPrecision = signal(false);
  private readonly chosen = signal(0);

  /** The sum runs over every position of the text, from 0 to the last one. */
  protected readonly softmaxFormula = computed(
    () => String.raw`A_{ij} = \frac{e^{S_{ij} + M_{ij}}}{\sum\limits_{k=0}^{${this.labels().length - 1}} e^{S_{ik} + M_{ik}}}`,
  );
  protected readonly headFormula = String.raw`\vec{h}_i = \sum_{k \le i} A_{ik}\,\vec{V}_k`;
  protected readonly projectionFormula = String.raw`\vec{\mathrm{out}} = \vec{H} \cdot \mathbf{W}_O`;

  protected readonly labels = computed(() =>
    (this.store.forward()?.tokenTexts ?? []).map((t, i) => `${tokenLabel(t)}${i}`),
  );

  /** The selected position, limited to the positions of the current result. */
  private readonly row = computed(() => Math.min(this.store.position(), this.labels().length - 1));

  /** Column and result labels in vector notation, for the current reading position and head. */
  protected readonly termLabel = computed(() => String.raw`\boldsymbol{A_{${this.row()}k} \times \vec{V}_k}`);
  protected readonly resultLabel = computed(() => String.raw`\boldsymbol{A_{${this.row()}k}\,\vec{V}_k}`);
  protected headLabel(head: number): string {
    return String.raw`\vec{h}^{(${head})}_{${this.row()}}`;
  }
  protected readonly concatLabel = computed(() => {
    const heads = this.example()?.heads ?? [];
    const parts = heads.map((h) => this.headLabel(h.head)).join(String.raw`,\ `);
    return String.raw`\vec{H}_{${this.row()}} = \mathrm{Concat}(${parts})`;
  });

  protected readonly arrowLabel = computed(() => String.raw`\vec{H}_{${this.row()}} \cdot \mathbf{W}_O`);

  /** The head that supplied
 a dimension of the concatenated vector. */
  protected headOf(dimension: number): number {
    return Math.floor(dimension / (this.store.model()?.config.headSize ?? 1));
  }

  protected readonly example = computed(() => {
    const forward = this.store.forward();
    const config = this.store.model()?.config;
    if (!forward || !config) return null;
    const weights = this.store.weights()?.tensors ?? [];
    return attentionExample(forward.trace, weights, config, forward.tokens.length, this.row());
  });

  protected readonly rowLabel = computed(() => this.labels()[this.row()] ?? '');
  protected readonly dim = computed(() => Math.min(this.chosen(), (this.example()?.columns.length ?? 1) - 1));
  protected readonly column = computed(() => this.example()?.columns[this.dim()] ?? null);
  protected readonly allColumnsMatch = computed(() => this.example()?.columns.every((c) => c.matches) ?? true);

  protected f(value: number): string {
    return this.fullPrecision() ? String(value).replace('-', '−') : fmt(value);
  }

  protected list(values: readonly number[]): string {
    return `[${values.map((v) => this.f(v)).join(', ')}]`;
  }

  protected choose(dimension: number): void {
    this.chosen.set(dimension);
  }
}
