import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { LogitsCard } from './logits-card';
import { LOGIT_WEIGHTS, TRACE } from './logits-explanation.spec';

describe('LogitsCard', () => {
  let fixture: ComponentFixture<LogitsCard>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LogitsCard],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set(MODEL);
    store.weights.set({ tensors: LOGIT_WEIGHTS });
    store.forward.set({ ...FORWARD, trace: TRACE });
    store.selectPosition(1);
    make('norm');
  });

  /** The card is shown once per stage: LayerNorm 3 (norm) or Logits (logit). */
  function make(part: 'norm' | 'logit') {
    fixture = TestBed.createComponent(LogitsCard);
    fixture.componentRef.setInput('part', part);
    el = fixture.nativeElement;
    fixture.detectChanges();
  }

  const buttons = (group: string) => Array.from(el.querySelectorAll<HTMLButtonElement>(`button[data-group="${group}"]`));
  const text = (id: string) => el.querySelector(`[data-testid="${id}"]`)?.textContent ?? '';
  const click = (group: string, i: number) => {
    buttons(group)[i].click();
    fixture.detectChanges();
  };

  it('shows only the dimensions on LayerNorm 3', () => {
    expect(buttons('norm').length).toBe(2);
    expect(buttons('logit').length).toBe(0);
    expect(el.querySelector('[data-testid="logits-rank"]')).toBeNull();
  });

  it('shows one button per character, with three ranks, and no dimensions on Logits', () => {
    make('logit');
    expect(buttons('norm').length).toBe(0);
    expect(buttons('logit').length).toBe(4);
    expect(el.querySelectorAll('[data-testid="logits-rank"]').length).toBe(3);
  });

  it('explains a dimension of the final norm', () => {
    click('norm', 0);
    expect(buttons('norm')[0].getAttribute('aria-pressed')).toBe('true');
    expect(el.querySelectorAll('[data-testid="logits-steps"] li').length).toBe(5);
    expect(text('logits-result')).toContain("The model's value is −1.000");
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('explains a logit', () => {
    make('logit');
    click('logit', 2);
    expect(el.querySelectorAll('[data-testid="logits-terms"] tbody tr').length).toBe(2);
    expect(text('logits-result')).toContain("The model's logit is 7.000");
    expect(text('logits-sum').trim()).toBe('7.000');
    expect(el.querySelector('[role="alert"]')).toBeNull();
  });

  it('moves the one tab stop with the arrow keys', () => {
    make('logit');
    expect(buttons('logit').map((b) => b.tabIndex)).toEqual([0, -1, -1, -1]);
    buttons('logit')[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'End' }));
    fixture.detectChanges();
    expect(buttons('logit').map((b) => b.tabIndex)).toEqual([-1, -1, -1, 0]);
  });

  it('follows the reading position', () => {
    make('logit');
    click('logit', 1);
    const before = text('logits-result');
    store.selectPosition(0);
    fixture.detectChanges();
    expect(text('logits-result')).not.toBe(before);
  });

  it('shows full precision on request', () => {
    make('logit');
    click('logit', 1);
    const rounded = text('logits-result');
    (el.querySelector('#logits-precision') as HTMLInputElement).click();
    fixture.detectChanges();
    expect(text('logits-result').length).toBeGreaterThan(rounded.length);
  });

  it('warns on a mismatch and says when data is missing', () => {
    make('logit');
    store.weights.set({
      tensors: LOGIT_WEIGHTS.map((x) => (x.name === 'tok_emb' ? { ...x, values: x.values.map(() => 9) } : x)),
    });
    click('logit', 0);
    expect(el.querySelector('[role="alert"]')).not.toBeNull();
    store.weights.set({ tensors: [] });
    fixture.detectChanges();
    expect(text('logits-explain')).toContain('unavailable');
    store.forward.set({ ...FORWARD, trace: [] });
    fixture.detectChanges();
    expect(text('logits-unavailable')).toContain('unavailable');
  });
});
