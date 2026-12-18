import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { FFN_WEIGHTS, TRACE } from './ffn-explanation.spec';
import { FfnPrePanel } from './ffn-pre-panel';

describe('FfnPrePanel', () => {
  let fixture: ComponentFixture<FfnPrePanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FfnPrePanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2, feedForward: 3 } });
    store.weights.set({ tensors: FFN_WEIGHTS });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(1);
    fixture = TestBed.createComponent(FfnPrePanel);
    fixture.componentRef.setInput('neuron', 0);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const sum = () => el.querySelector('[data-testid="pre-sum"]')?.textContent ?? '';

  it('shows one term per input and the traced result', () => {
    expect(el.querySelectorAll('table:not([data-testid]) tbody tr').length).toBe(2);
    const sources = el.querySelector('[data-testid="pre-sources"]')?.textContent ?? '';
    expect(sources).toContain('block0.ffn.w1');
    expect(sources).toContain('block0.ffn.b1');
    expect(el.querySelector('[data-testid="pre-result"]')?.textContent?.trim()).toBeTruthy();
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('follows the reading position', () => {
    const before = sum();
    store.selectPosition(0);
    fixture.detectChanges();
    expect(sum()).not.toBe(before);
  });

  it('warns on a mismatch and says when data is missing', () => {
    store.weights.set({
      tensors: FFN_WEIGHTS.map((x) => (x.name === 'block0.ffn.b1' ? { ...x, values: [9, 9, 9] } : x)),
    });
    fixture.detectChanges();
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.weights.set({ tensors: [] });
    fixture.detectChanges();
    expect(el.textContent).toContain('unavailable');
  });
});
