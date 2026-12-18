import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { FfnActPanel } from './ffn-act-panel';
import { TRACE } from './ffn-explanation.spec';

describe('FfnActPanel', () => {
  let fixture: ComponentFixture<FfnActPanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FfnActPanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2, feedForward: 3 } });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(1);
    fixture = TestBed.createComponent(FfnActPanel);
    fixture.componentRef.setInput('neuron', 0);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const steps = () => el.querySelector('[data-testid="act-steps"]')?.textContent ?? '';

  it('shows the GELU steps and the traced result', () => {
    expect(el.querySelectorAll('li').length).toBe(5);
    expect(steps()).toContain("The model's value is 9.500");
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('follows the reading position', () => {
    const before = steps();
    store.selectPosition(0);
    fixture.detectChanges();
    expect(steps()).not.toBe(before);
  });

  it('warns on a mismatch and says when data is missing', () => {
    store.forward.set({
      ...FORWARD,
      trace: TRACE.map((t) => (t.name === 'block0.ffn.act' ? { ...t, values: t.values.map(() => 99) } : t)),
    });
    fixture.detectChanges();
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.forward.set({ ...FORWARD, trace: [] });
    fixture.detectChanges();
    expect(el.textContent).toContain('unavailable');
  });
});
