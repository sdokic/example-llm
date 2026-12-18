import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { FfnCard } from './ffn-card';
import { FFN_WEIGHTS, TRACE } from './ffn-explanation.spec';

describe('FfnCard', () => {
  let fixture: ComponentFixture<FfnCard>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FfnCard],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 2, feedForward: 3 } });
    store.weights.set({ tensors: FFN_WEIGHTS });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(1);
    fixture = TestBed.createComponent(FfnCard);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const buttons = (layer: string) => Array.from(el.querySelectorAll<HTMLButtonElement>(`button[data-layer="${layer}"]`));
  const text = (id: string) => el.querySelector(`[data-testid="${id}"]`)?.textContent ?? '';
  const click = (layer: string, i: number) => {
    buttons(layer)[i].click();
    fixture.detectChanges();
  };

  it('shows one button per neuron and output, with sizes from the config', () => {
    expect(buttons('hidden').length).toBe(3);
    expect(buttons('out').length).toBe(2);
  });

  it('explains a hidden neuron with GELU and the curve', () => {
    click('hidden', 0);
    expect(buttons('hidden')[0].getAttribute('aria-pressed')).toBe('true');
    expect(el.querySelectorAll('[data-testid="ffn-terms"] tbody tr').length).toBe(2);
    expect(text('ffn-result')).not.toBe('');
    expect(el.querySelector('[role="alert"]')).toBeNull();
    expect(text('ffn-gelu')).toContain('GELU(9.500) = 9.500');
    expect(el.querySelectorAll('circle.other').length).toBe(3);
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('explains an output without GELU', () => {
    click('out', 1);
    expect(el.querySelectorAll('[data-testid="ffn-terms"] tbody tr').length).toBe(3);
    expect(text('ffn-result')).not.toBe('');
    expect(el.querySelector('[role="alert"]')).toBeNull();
    expect(el.querySelector('circle.chosen')).toBeNull();
  });

  it('moves the one tab stop with the arrow keys', () => {
    expect(buttons('hidden').map((b) => b.tabIndex)).toEqual([0, -1, -1]);
    buttons('hidden')[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'End' }));
    fixture.detectChanges();
    expect(buttons('hidden').map((b) => b.tabIndex)).toEqual([-1, -1, 0]);
  });

  it('follows the reading position', () => {
    click('hidden', 1);
    const before = text('ffn-sum');
    store.selectPosition(0);
    fixture.detectChanges();
    expect(text('ffn-sum')).not.toBe(before);
  });

  it('shows full precision on request', () => {
    click('hidden', 1);
    (el.querySelector('#ffn-precision') as HTMLInputElement).click();
    fixture.detectChanges();
    expect(text('ffn-result').trim()).toBe('−8');
  });

  const node = (id: string) => {
    el.querySelector(`[data-node="${id}"]`)!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    fixture.detectChanges();
  };

  it('shares the selection between the diagram and the buttons', () => {
    node('hidden-2');
    expect(buttons('hidden')[2].getAttribute('aria-pressed')).toBe('true');
    expect(el.querySelectorAll('app-ffn-diagram line.strong').length).toBe(2);
    click('out', 0);
    expect(el.querySelector('[data-node="out-0"]')!.classList).toContain('chosen');
    expect(el.querySelectorAll('app-ffn-diagram line.strong').length).toBe(3);
  });

  it('clears the selection on a second click or Escape, and ignores inputs', () => {
    node('in-0');
    expect(el.querySelector('[data-testid="ffn-explain"]')).toBeNull();
    node('out-1');
    node('out-1');
    expect(el.querySelector('[data-testid="ffn-explain"]')).toBeNull();
    node('hidden-0');
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    fixture.detectChanges();
    expect(el.querySelector('[data-testid="ffn-explain"]')).toBeNull();
    expect(el.querySelectorAll('line.faded').length).toBe(0);
  });

  it('describes the diagram and says when the weights are missing', () => {
    expect(el.querySelector('app-ffn-diagram svg')!.getAttribute('aria-label')).toContain('12 weights');
    store.weights.set({ tensors: [] });
    fixture.detectChanges();
    expect(el.querySelector('app-ffn-diagram')).toBeNull();
    expect(text('ffn-network-unavailable')).toContain('unavailable');
  });

  it('warns on a mismatch and says when data is missing', () => {
    store.weights.set({
      tensors: FFN_WEIGHTS.map((x) => (x.name === 'block0.ffn.b1' ? { ...x, values: [9, 9, 9] } : x)),
    });
    click('hidden', 0);
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.weights.set({ tensors: [] });
    fixture.detectChanges();
    expect(text('ffn-explain')).toContain('unavailable');
    store.forward.set({ ...FORWARD, trace: [] });
    fixture.detectChanges();
    expect(text('ffn-unavailable')).toContain('unavailable');
  });
});
