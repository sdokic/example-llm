import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { NamedTensor } from '../api/models';
import { LOGIT_WEIGHTS, TRACE } from '../logits/logits-explanation.spec';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { LayerNormOutput, LayerNormPanel } from './layer-norm-panel';

const CASES: [LayerNormOutput, string][] = [
  ['block0.ln1', 'embedding_sum'],
  ['block0.ln2', 'block0.resid1'],
  ['ln_f', 'block0.resid2'],
];

CASES.forEach(([output, source]) => describe(`LayerNormPanel for ${output}`, () => {
  // The final norm fixtures under this stage's names: position 1 has x = [1, 5], gain [2, 3], bias [1, -1].
  const rename = (list: NamedTensor[]) =>
    list.map((x) => ({ ...x, name: x.name.replace('block0.resid2', source).replace('ln_f', output) }));
  const WEIGHTS = rename(LOGIT_WEIGHTS);
  let fixture: ComponentFixture<LayerNormPanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LayerNormPanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2 } });
    store.weights.set({ tensors: WEIGHTS });
    store.forward.set({ ...FORWARD, trace: rename(TRACE) });
    store.selectPosition(1);
    fixture = TestBed.createComponent(LayerNormPanel);
    fixture.componentRef.setInput('output', output);
    fixture.componentRef.setInput('dimension', 0);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const text = (id: string) => el.querySelector(`[data-testid="${id}"]`)?.textContent ?? '';

  it('shows the input, the steps, the traced result and the sources', () => {
    expect(el.querySelectorAll('[data-testid="ln-input"] tbody tr').length).toBe(2);
    expect(text('ln-input')).not.toContain('(selected)');
    const selectedRows = el.querySelectorAll('[data-testid="ln-input"] tbody tr.row-selected.table-active');
    expect(selectedRows.length).toBe(1);
    expect(selectedRows[0].getAttribute('aria-current')).toBe('true');
    expect(text('ln-steps')).toContain('mean μ of x = 3.000');
    expect(text('ln-steps')).toContain("The model's value is −1.000");
    expect(text('ln-sources')).toContain(`${output}.gain`);
    expect(text('ln-sources')).toContain(`${output}.bias`);
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('names its input, and mentions Residual 2 only for LayerNorm 2', () => {
    expect(el.textContent).toContain(source);
    expect(el.textContent!.includes('Residual 2')).toBe(output === 'block0.ln2');
  });

  it('names the formula, and mentions logits only for the final norm', () => {
    const name = output === 'ln_f' ? String.raw`ln\_f` : output;
    expect(el.querySelector('app-math annotation')?.textContent).toContain(String.raw`\mathrm{${name}}`);
    expect(el.textContent!.includes('Next, each logit')).toBe(output === 'ln_f');
  });

  it('follows the reading position', () => {
    const before = text('ln-steps');
    store.selectPosition(0);
    fixture.detectChanges();
    expect(text('ln-steps')).not.toBe(before);
  });

  it('warns on a mismatch and says when data is missing', () => {
    store.weights.set({
      tensors: WEIGHTS.map((x) => (x.name === `${output}.bias` ? { ...x, values: [9, 9] } : x)),
    });
    fixture.detectChanges();
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.weights.set({ tensors: [] });
    fixture.detectChanges();
    expect(el.textContent).toContain('unavailable');
  });
}));
