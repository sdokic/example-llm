import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { formatProbability, Probabilities, probabilityWidth, sortedBars, TOP_COUNT } from './probabilities';

describe('probability presentation', () => {
  it('sorts largest first and preserves relative widths for existing consumers', () => {
    const bars = sortedBars([0.1, 0.5, 0.4], ['a', 'b', 'c']);
    expect(bars.map(b => b.label)).toEqual(['b', 'c', 'a']);
    expect(bars[0].percent).toBe(100);
    expect(bars[1].percent).toBeCloseTo(80);
  });

  it('preserves exact values and breaks exact ties by token ID without mutating input', () => {
    const input = [0.123456789, 0.4, 0.4, 0.399999999];
    const bars = sortedBars(input, ['a', 'b', 'c', 'd']);
    expect(bars.map(b => b.token)).toEqual([1, 2, 3, 0]);
    expect(bars[3].probability).toBe(0.123456789);
    expect(input).toEqual([0.123456789, 0.4, 0.4, 0.399999999]);
  });

  for (const [value, display] of [
    [0, '0.0%'], [1, '100.0%'], [0.4, '40.0%'],
    [0.000999999, '<0.1%'], [0.001, '0.1%'], [Number.MIN_VALUE, '<0.1%'],
  ] as const) it(`formats ${value} as ${display}`, () => {
    expect(formatProbability(value)).toBe(display);
  });

  it('uses actual probability for absolute and the largest value for relative widths', () => {
    expect(probabilityWidth(0.4, 0.4, 'absolute')).toBe(40);
    expect(probabilityWidth(0.2, 0.4, 'absolute')).toBe(20);
    expect(probabilityWidth(0.4, 0.4, 'relative')).toBe(100);
    expect(probabilityWidth(0.2, 0.4, 'relative')).toBe(50);
  });

  it('handles empty and all-zero values without invalid widths', () => {
    expect(sortedBars([], [])).toEqual([]);
    expect(sortedBars([0, 0], ['a', 'b']).map(b => b.percent)).toEqual([0, 0]);
    for (const scale of ['absolute', 'relative'] as const) {
      expect(probabilityWidth(0, 0, scale)).toBe(0);
      expect(probabilityWidth(Number.NaN, 0, scale)).toBe(0);
    }
  });
});

describe('Probabilities', () => {
  let fixture: ComponentFixture<Probabilities>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Probabilities],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    fixture = TestBed.createComponent(Probabilities);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const rows = () => Array.from(el.querySelectorAll<HTMLElement>('.prob-list > li'));
  const widths = () => rows().map(row => row.querySelector<HTMLElement>('.prob-bar')!.style.width);
  const setScale = (value: string) => {
    const select = el.querySelector<HTMLSelectElement>('select')!;
    select.value = value;
    select.dispatchEvent(new Event('change'));
    fixture.detectChanges();
  };
  const setProbabilities = (values: number[]) => {
    const forward = store.forward()!;
    store.forward.set({ ...forward, trace: [
      ...forward.trace.filter(t => t.name !== 'probabilities'),
      { name: 'probabilities', shape: [2, values.length], values: [...values, ...values] },
    ] });
    fixture.detectChanges();
  };

  it('defaults to absolute widths with percentages, an emphasized leader and decorative bars', () => {
    expect(rows().length).toBe(4);
    expect(el.querySelector<HTMLSelectElement>('select')!.value).toBe('absolute');
    expect(el.querySelector('select')!.getAttribute('aria-label')).toBe('Bar scale');
    expect(widths()).toEqual(['40%', '30%', '20%', '10%']);
    expect(rows()[0].textContent).toContain('40.0%');
    expect(rows()[0].classList.contains('prob-leading')).toBeTrue();
    expect(el.querySelectorAll('.prob-leading').length).toBe(1);
    expect(rows()[0].querySelector('.prob-track')!.getAttribute('aria-hidden')).toBe('true');
    expect(rows()[0].querySelector('.visually-hidden')).not.toBeNull();
    expect(rows()[0].title).toContain('0.4');
    expect(el.textContent).toContain('top 4 of 4');
    expect(el.textContent).toContain('a 40% probability fills 40%');
  });

  it('changes only bar lengths when the scale changes, keeping candidates and percentages', () => {
    const labels = rows().map(row => row.textContent);
    setScale('relative');
    expect(widths()[0]).toBe('100%');
    expect(widths()[2]).toBe('50%');
    expect(rows().map(row => row.textContent)).toEqual(labels);
    expect(el.textContent).toContain('A full bar does not mean 100% probability');
    setScale('absolute');
    expect(widths()).toEqual(['40%', '30%', '20%', '10%']);
  });

  it('keeps the chosen scale across inspected-position and prompt updates', async () => {
    setScale('relative');
    store.selectPosition(0);
    fixture.detectChanges();
    expect(rows()[0].title).toContain('Token 3');
    expect(el.textContent).toContain('After position 0');
    expect(el.querySelector<HTMLSelectElement>('select')!.value).toBe('relative');
    await store.setText('ab');
    fixture.detectChanges();
    expect(el.querySelector<HTMLSelectElement>('select')!.value).toBe('relative');
    expect(widths()[0]).toBe('100%');
  });

  it('exposes exact unrounded values as text and in a native disclosure with character and ID', () => {
    setProbabilities([0.123456789, 0.000001, 0, 0.876542211]);
    const summary = el.querySelector('summary')!;
    const details = el.querySelector('details')!;
    expect(summary.textContent).toContain('Exact probabilities');
    expect(details.open).toBeFalse();
    summary.click();
    expect(details.open).toBeTrue();
    expect(details.textContent).toContain('0.123456789');
    expect(details.textContent).toContain('Token ID');
    expect(details.textContent).toContain('space');
    expect(rows().find(row => row.title.startsWith('Token 1:'))!.textContent).toContain('<0.1%');
    expect(rows().find(row => row.title.startsWith('Token 0:'))!.querySelector('.prob-value .visually-hidden')!.textContent)
      .toContain('exact probability 0.123456789');
  });

  it('emphasizes all equal leaders and updates the emphasis for another position', () => {
    setProbabilities([0.4, 0.4, 0.2, 0]);
    expect(rows().slice(0, 2).map(row => row.title)).toEqual(['Token 0: 0.4', 'Token 1: 0.4']);
    expect(rows().map(row => row.classList.contains('prob-leading'))).toEqual([true, true, false, false]);
    const forward = store.forward()!;
    store.forward.set({ ...forward, trace: [
      { name: 'probabilities', shape: [2, 4], values: [0, 0.1, 0.8, 0.1, 0.4, 0.4, 0.2, 0] },
    ] });
    store.selectPosition(0);
    fixture.detectChanges();
    expect(el.querySelectorAll('.prob-leading').length).toBe(1);
    expect(rows()[0].classList.contains('prob-leading')).toBeTrue();
    expect(rows()[0].title).toBe('Token 2: 0.8');
    expect(rows()[0].textContent).toContain('80.0%');
  });

  it('does not turn nearly equal probabilities into a tie through display rounding', () => {
    setProbabilities([0.4, 0.399999999, 0.2, 0.000000001]);
    expect(el.querySelectorAll('.prob-leading').length).toBe(1);
    expect(rows()[0].textContent).toContain('40.0%');
    expect(rows()[1].textContent).toContain('40.0%');
  });

  it('shows only the top five, emphasizing ties even when some leaders are outside the list', () => {
    const model = store.model()!;
    store.model.set({ ...model, vocabulary: ['a', 'b', 'c', 'd', 'e', 'f'],
      config: { ...model.config, vocabSize: 6 } });
    setProbabilities([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]);
    expect(rows().length).toBe(TOP_COUNT);
    expect(el.textContent).toContain('top 5 of 6');
    expect(el.querySelectorAll('.prob-leading').length).toBe(5);
    expect(rows()[4].title).toContain('Token 4');
  });

  it('keeps all-zero results neutral in either scale', () => {
    setProbabilities([0, 0, 0, 0]);
    expect(el.querySelector('.prob-leading')).toBeNull();
    expect(widths()).toEqual(['0%', '0%', '0%', '0%']);
    setScale('relative');
    expect(widths()).toEqual(['0%', '0%', '0%', '0%']);
    expect(rows()[0].textContent).toContain('0.0%');
  });

  it('shows an empty state with no candidate or disclosure when trace data is missing', () => {
    store.forward.set(null);
    fixture.detectChanges();
    expect(rows()).toEqual([]);
    expect(el.querySelector('details')).toBeNull();
    expect(el.textContent).toContain('Enter some text');
    expect(el.querySelector('select')).not.toBeNull();
  });

  it('clears retained candidates after a failed prompt update and keeps the chosen scale', async () => {
    setScale('relative');
    const api = TestBed.inject(ApiService) as unknown as StubApi;
    api.forwardError = 'Unsupported character';
    await store.setText('ab');
    fixture.detectChanges();
    expect(store.forwardError()).toContain('Unsupported character');
    expect(rows()).toEqual([]);
    expect(el.querySelector('details')).toBeNull();
    expect(el.querySelector<HTMLSelectElement>('select')!.value).toBe('relative');
    expect(el.querySelector('section')!.getAttribute('aria-busy')).toBe('false');
  });

  it('marks retained predictions as outdated and busy while an edit is pending, then clears it', async () => {
    const section = el.querySelector('section')!;
    const pending = store.setText('ab');
    fixture.detectChanges();
    expect(section.getAttribute('aria-busy')).toBe('true');
    expect(section.textContent).toContain('Updating...');
    expect(section.querySelector('[data-outdated]')).not.toBeNull();
    expect(rows().length).toBe(4);
    await pending;
    fixture.detectChanges();
    expect(section.getAttribute('aria-busy')).toBe('false');
    expect(section.querySelector('[data-outdated]')).toBeNull();
  });
});
