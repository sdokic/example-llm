import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { NamedTensor } from '../api/models';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { EmbeddingPanel } from './embedding-panel';

// Hand-made values, not real model output. Both positions match the calculation.
const WEIGHTS: NamedTensor[] = [
  { name: 'tok_emb', shape: [2, 2], values: [1, 2, 3, 4] },
  { name: 'pos_emb', shape: [2, 2], values: [10, 20, 30, 40] },
];
const TRACE: NamedTensor[] = [{ name: 'embedding_sum', shape: [2, 2], values: [11, 22, 33, 44] }];
const NAMES = ['tok_emb[0][0]', 'pos_emb[0][0]', 'token id', 'only operation is addition'];
const EXPECTED = ['11.000', '33.000'];

describe('EmbeddingPanel', () => {
  let fixture: ComponentFixture<EmbeddingPanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [EmbeddingPanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2, feedForward: 2 } });
    store.weights.set({ tensors: WEIGHTS });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(0);
    fixture = TestBed.createComponent(EmbeddingPanel);
    fixture.componentRef.setInput('dimension', 0);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const result = () => el.querySelector('[data-testid="embedding-terms"] tfoot')!.textContent!;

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
