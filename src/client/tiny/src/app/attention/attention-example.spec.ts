import { TestBed } from '@angular/core/testing';
import { ModelConfig, NamedTensor } from '../api/models';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL, WEIGHTS } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { attentionExample } from './attention-example';
import { AttentionExamplePanel } from './attention-example-panel';
import { AttentionJump } from './attention-jump';
import { STAGES } from '../stages';

// Hand-made sample (not model output): 2 positions, 2 heads of size 1.
const CONFIG: ModelConfig = { ...MODEL.config, heads: 2, headSize: 1, dModel: 2 };
const t = (name: string, values: number[]): NamedTensor => ({ name, shape: [2, values.length / 2], values });
const head = (h: number, scores: number[], weights: number[], v: number[], output: number[]) => [
  t(`block0.attn.head${h}.masked_scores`, scores),
  t(`block0.attn.head${h}.weights`, weights),
  t(`block0.attn.head${h}.v`, v),
  t(`block0.attn.head${h}.output`, output),
];
// Row 1: head 0 weights 0.25/0.75 (scores 0 and ln 3), values 4 and 8 -> 7. Head 1 weights 0.5/0.5 -> 3.
const TRACE = [
  ...head(0, [5, -1e9, 0, Math.log(3)], [1, 0, 0.25, 0.75], [4, 8], [4, 7]),
  ...head(1, [2, -1e9, 1000, 1000], [1, 0, 0.5, 0.5], [2, 4], [2, 3]),
  // concat rows [4, 2] and [7, 3]; out = concat · [[1, 2], [3, 4]]
  t('block0.attn.concat', [4, 2, 7, 3]),
  t('block0.attn.out', [10, 16, 16, 26]),
];
const WO = [t('block0.attn.wo', [1, 2, 3, 4])];

describe('attentionExample', () => {
  const build = (row: number, trace = TRACE, weights = WO) => attentionExample(trace, weights, CONFIG, 2, row)!;

  it('shows softmax, the weighted values, the concatenation and the projection', () => {
    const e = build(1);
    expect(e.heads[0].expSum).toBeCloseTo(4 / 3, 6);
    expect(e.heads[0].terms.map((x) => x.product[0])).toEqual([1, 6]);
    expect(e.heads[1].expSum).toBe(2); // large scores stay finite
    expect(e.concat).toEqual([7, 3]);
    // Column j of W_O, not row j.
    expect(e.columns[0].terms.map((x) => x.w)).toEqual([1, 3]);
    expect(e.columns.map((c) => c.sum)).toEqual([16, 26]);
    expect(e.heads.every((h) => h.weightsMatch && h.outputMatches)).toBeTrue();
    expect(e.concatMatches && e.columns.every((c) => c.matches)).toBeTrue();
  });

  it('masks later positions, so the first position has one weight of 1', () => {
    const [h] = build(0).heads;
    expect(h.positions.map((p) => [p.score, p.exp, p.weight])).toEqual([[5, 1, 1], [null, 0, 0]]);
    expect(h.terms.length).toBe(1);
  });

  it('reports mismatches', () => {
    const wrong = TRACE.map((x) => (x.name === 'block0.attn.out' ? t(x.name, [0, 0, 0, 0]) : x));
    expect(build(1, wrong).columns[0].matches).toBeFalse();
  });

  it('recognizes a switched-off head', () => {
    const off = TRACE.map((x) => (x.name === 'block0.attn.head0.output' ? t(x.name, [0, 0]) : x));
    expect(build(1, off).heads[0].switchedOff).toBeTrue();
  });

  it('returns null when a value is missing', () => {
    expect(attentionExample(TRACE, [], CONFIG, 2, 1)).toBeNull();
    expect(attentionExample(TRACE.slice(1), WO, CONFIG, 2, 1)).toBeNull();
  });

  describe('panel', () => {
    async function render() {
      await TestBed.configureTestingModule({
        imports: [AttentionExamplePanel],
        providers: [{ provide: ApiService, useValue: new StubApi() }],
      }).compileComponents();
      const store = TestBed.inject(ModelStore);
      await store.load();
      store.model.set({ ...MODEL, config: CONFIG });
      store.weights.set({ tensors: [...WEIGHTS.tensors, ...WO] });
      store.forward.set({ ...FORWARD, trace: TRACE });
      store.position.set(1);
      const fixture = TestBed.createComponent(AttentionExamplePanel);
      fixture.detectChanges();
      return { fixture, store, el: fixture.nativeElement as HTMLElement };
    }
    const text = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`)!.textContent!;

    const concat = (el: Element) =>
      [...el.querySelectorAll('[data-testid="example-concat"] span')].map((c) => c.textContent!.trim()).join(' ');

    for (const kind of ['input', 'output'] as const) {
      it(`jumps to the matching ${kind === 'input' ? 'head output value' : 'projection output'} and restores the originating focus`, async () => {
        const { fixture, store, el } = await render();
        document.body.appendChild(el);
        store.selectStage(STAGES.findIndex((s) => s.id === 'attention'));
        fixture.detectChanges();
        const tensor = kind === 'input' ? 'block0.attn.concat' : 'block0.attn.out';
        const source = document.createElement('div');
        source.dataset['projectionSource'] = tensor;
        source.innerHTML = '<button data-index="1">Source</button>';
        document.body.appendChild(source);
        try {
          const scroll = spyOn(HTMLElement.prototype, 'scrollIntoView');
          const reduced = kind === 'input';
          spyOn(window, 'matchMedia').and.returnValue({ matches: reduced } as MediaQueryList);
          const jump = TestBed.inject(AttentionJump);
          jump.request.set({ tensor, dimension: 1 });
          fixture.detectChanges();
          await fixture.whenStable();
          const target = el.querySelector<HTMLElement>(
            kind === 'input' ? '[data-projection-input="1"]' : '[data-projection-output="1"]')!;
          expect(document.activeElement).toBe(target);
          expect(scroll).toHaveBeenCalledWith({ block: 'center', behavior: reduced ? 'auto' : 'smooth' });
          expect(jump.request()).toBeNull();
          scroll.calls.reset();
          jump.request.set({ tensor, dimension: 1 });
          fixture.detectChanges();
          await fixture.whenStable();
          expect(scroll).toHaveBeenCalledTimes(1);
          if (kind === 'output') {
            expect(target.getAttribute('aria-pressed')).toBe('true');
            expect(text(el, 'example-total')).toContain('26.000');
          }
          const back = [...el.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent?.includes('Back to the stage row'))!;
          back.click();
          expect(document.activeElement).toBe(source.querySelector('button'));
          scroll.calls.reset();
          el.querySelector<HTMLButtonElement>('[data-projection-output="0"]')!.click();
          fixture.detectChanges();
          expect(scroll).not.toHaveBeenCalled();
          store.selectStage(0);
          fixture.detectChanges();
          expect(el.textContent).not.toContain('Back to the stage row');
        } finally {
          source.remove();
          el.remove();
        }
      });
    }

    it('follows the reading position and the chosen output dimension', async () => {
      const { fixture, store, el } = await render();
      expect(el.querySelectorAll('[data-testid="example-softmax"]').length).toBe(2);
      expect(concat(el)).toContain('7.000 3.000');
      const second = el.querySelectorAll<HTMLButtonElement>('[role="group"] button')[1];
      second.click();
      fixture.detectChanges();
      expect(second.getAttribute('aria-pressed')).toBe('true');
      expect(text(el, 'example-total')).toContain('26.000');
      store.position.set(0);
      fixture.detectChanges();
      expect(concat(el)).toContain('4.000 2.000');
      expect(el.textContent).toContain('−∞');
      expect(el.querySelector('[role="alert"]')).toBeNull();
    });

    it('renders the vector notation without KaTeX errors', async () => {
      const { fixture, el } = await render();
      await fixture.whenStable();
      expect(el.querySelectorAll('.katex').length).toBeGreaterThan(5);
      expect(el.querySelector('.katex-error')).toBeNull();
      const sources = Array.from(el.querySelectorAll('annotation')).map((x) => x.textContent!);
      expect(sources.some((x) => x.includes(String.raw`\times \vec{V}_k`))).toBeTrue();
      // A lost backslash would leave a control character in a formula.
      expect(sources.some((x) => /[\x00-\x1f]/.test(x))).toBeFalse();
    });

    it('warns on a mismatch and says when values are missing', async () => {
      const { fixture, store, el } = await render();
      store.forward.set({
        ...FORWARD,
        trace: TRACE.map((x) => (x.name === 'block0.attn.concat' ? t(x.name, [0, 0, 0, 0]) : x)),
      });
      fixture.detectChanges();
      expect(el.querySelector('[role="alert"]')).not.toBeNull();
      store.forward.set(FORWARD);
      fixture.detectChanges();
      expect(el.textContent).toContain('unavailable');
    });
  });
});
