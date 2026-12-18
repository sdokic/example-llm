import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { NamedTensor } from '../api/models';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { LogitPanel } from './logit-panel';

// Hand-made values, not real model output. Both positions match the calculation.
const WEIGHTS: NamedTensor[] = [{ name: 'tok_emb', shape: [4, 2], values: [1, 2, 3, 4, 5, 6, 7, 8] }];
const TRACE: NamedTensor[] = [
  { name: 'ln_f', shape: [2, 2], values: [1, 1, 2, 2] },
  { name: 'logits', shape: [2, 4], values: [3, 7, 11, 15, 6, 14, 22, 30] },
];
const NAMES = ['How the logit of', 'tok_emb', 'ln_f', 'no bias', 'same table'];
const EXPECTED = ['3.000', '6.000'];

describe('LogitPanel', () => {
  let fixture: ComponentFixture<LogitPanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LogitPanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2, feedForward: 2 } });
    store.weights.set({ tensors: WEIGHTS });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(0);
    fixture = TestBed.createComponent(LogitPanel);
    fixture.componentRef.setInput('token', 0);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const result = () => el.querySelector('[data-testid="logit-result"]')!.textContent!;

  it('shows the calculation with the tensor names and no warning', () => {
    for (const name of NAMES) expect(el.textContent).toContain(name);
    expect(result()).toContain(EXPECTED[0]);
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('follows the reading position', () => {
    store.selectPosition(1);
    fixture.detectChanges();
    expect(result()).toContain(EXPECTED[1]);
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('warns on a mismatch and says when data is missing', () => {
    // Only the result tensor (the last one) is changed.
    const wrong = TRACE.map((t, i) => (i < TRACE.length - 1 ? t : { ...t, values: t.values.map((v) => v + 1) }));
    store.forward.set({ ...FORWARD, trace: wrong });
    fixture.detectChanges();
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.forward.set({ ...FORWARD, trace: [] });
    fixture.detectChanges();
    expect(el.textContent).toContain('unavailable');
  });
});
