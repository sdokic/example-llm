import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { SoftmaxPanel } from './softmax-panel';

describe('SoftmaxPanel', () => {
  // Logits that are the logarithms of the probabilities, so softmax gives them back.
  const probabilities = [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1];
  const trace = [
    { name: 'logits', shape: [2, 4], values: probabilities.map(Math.log) },
    { name: 'probabilities', shape: [2, 4], values: probabilities },
  ];
  let fixture: ComponentFixture<SoftmaxPanel>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SoftmaxPanel],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.forward.set({ ...FORWARD, trace });
    store.selectPosition(1);
    fixture = TestBed.createComponent(SoftmaxPanel);
    fixture.componentRef.setInput('token', 1);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const text = (id: string) => el.querySelector(`[data-testid="${id}"]`)?.textContent ?? '';

  it('shows the steps, every character and the notes', () => {
    expect(text('softmax-steps')).toContain("The model's value is 0.3000");
    expect(el.querySelectorAll('[data-testid="softmax-all"] tbody tr').length).toBe(4);
    expect(text('softmax-all')).not.toContain('(selected)');
    const selectedRows = el.querySelectorAll('[data-testid="softmax-all"] tbody tr.row-selected.table-active');
    expect(selectedRows.length).toBe(1);
    expect(selectedRows[0].textContent).toContain('b');
    expect(text('softmax-all')).toContain('1.0000');
    expect(el.textContent).toContain('no learned');
    expect(el.textContent).toContain('No temperature or top-k');
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('follows the reading position', () => {
    store.selectPosition(0);
    fixture.detectChanges();
    expect(text('softmax-steps')).toContain("The model's value is 0.2000");
  });

  it('warns on a mismatch and says when data is missing', () => {
    store.forward.set({ ...FORWARD, trace: [{ ...trace[0], values: Array(8).fill(0) }, trace[1]] });
    fixture.detectChanges();
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.forward.set({ ...FORWARD, trace: [] });
    fixture.detectChanges();
    expect(el.textContent).toContain('unavailable');
  });
});
