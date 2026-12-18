import { ComponentFixture, TestBed } from '@angular/core/testing';
import { flattenWeights } from '../param-map/flatten';
import { TrainingCompare } from './compare';

const state = (a: number[], b: number[], name = 'ln_f.gain') =>
  flattenWeights([
    { name: 'tok_emb', shape: [2, 2], values: a },
    { name, shape: [2], values: b },
  ]);

describe('TrainingCompare', () => {
  let fixture: ComponentFixture<TrainingCompare>;
  let el: HTMLElement;
  const set = (name: string, value: unknown) => fixture.componentRef.setInput(name, value);
  const text = (id: string) => el.querySelector(`[data-testid="${id}"]`)?.textContent ?? '';

  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [TrainingCompare] }).compileComponents();
    fixture = TestBed.createComponent(TrainingCompare);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  it('says to start a run when there is no snapshot', () => {
    expect(text('compare-unavailable')).toContain('Start a run to compare');
    expect(el.querySelector('select')).toBeNull();
    expect(el.querySelector('canvas')).toBeNull();
  });

  it('offers only the loaded model pair at step 0 and explains why the other is missing', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([0, 0, 0, 0], [1, 1]));
    set('loaded', state([1, 1, 1, 1], [1, 1]));
    set('snapshotStep', 0);
    fixture.detectChanges();
    const options = [...el.querySelectorAll('#cmp-pair option')].map((o) => o.textContent?.trim());
    expect(options).toEqual(['Loaded model to latest snapshot']);
    expect(text('compare-unavailable')).toContain('later snapshot is needed');
  });

  it('shows start-of-run change, with a scale text, a table and an empty-change note when nothing moved', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([0, 0, 0, 0], [1, 1]));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(text('compare-empty')).toContain('No parameter differs');
    set('latest', state([0.5, 0, -0.25, 0], [1, 1.125]));
    fixture.detectChanges();
    expect(text('compare-max')).toContain('0.5');
    expect(text('compare-scale')).toContain('0.5');
    const rows = [...el.querySelectorAll('[data-testid="compare-summary"] tbody tr')].map((r) => r.textContent);
    expect(rows.length).toBe(2);
    expect(rows[0]).toContain('tok_emb'); // largest first
    expect(rows[0]).toContain('4'); // count from data
    const top = [...el.querySelectorAll('[data-testid="compare-top"] tbody tr')].map((r) => r.textContent);
    expect(top[0]).toContain('+0.5');
    expect(top[1]).toContain('-0.25');
  });

  it('switches between overall and per tensor scale and says which', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([0.5, 0, 0, 0], [1, 1.01]));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(text('compare-scale')).toContain('over all parameters');
    const select = el.querySelector('#cmp-scale') as HTMLSelectElement;
    select.value = 'tensor';
    select.dispatchEvent(new Event('change'));
    fixture.detectChanges();
    expect(text('compare-scale')).toContain('not comparable');
  });

  it('changes the pair and the table with the selector', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([1, 0, 0, 0], [1, 1]));
    set('loaded', state([4, 0, 0, 0], [1, 1]));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(text('compare-max')).toContain('1');
    const select = el.querySelector('#cmp-pair') as HTMLSelectElement;
    select.value = 'loaded';
    select.dispatchEvent(new Event('change'));
    fixture.detectChanges();
    expect(text('compare-max')).toContain('3');
    expect(text('compare-note')).toContain('not what training changed');
  });

  it('shows the reason and no canvas for mismatched layouts', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([0, 0, 0, 0], [1, 1], 'other'));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(text('compare-error')).toContain('cannot be compared');
    expect(text('compare-error')).toContain('other');
    expect(el.querySelector('canvas')).toBeNull();
    expect(el.querySelector('[data-testid="compare-summary"]')).toBeNull();
  });

  it('marks the comparison incomplete after a failure but keeps it', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([1, 0, 0, 0], [1, 1]));
    set('snapshotStep', 300);
    set('failed', true);
    fixture.detectChanges();
    expect(text('compare-incomplete')).toContain('incomplete');
    expect(el.querySelector('canvas')).not.toBeNull();
  });

  it('announces once when the comparison appears and not on refresh', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([1, 0, 0, 0], [1, 1]));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(text('compare-announce')).toBe('A weight comparison is available.');
    set('latest', state([2, 0, 0, 0], [1, 1]));
    set('snapshotStep', 600);
    fixture.detectChanges();
    expect(text('compare-announce')).toBe('A weight comparison is available.');
  });

  it('has no selection or edit action', () => {
    set('baseline', state([0, 0, 0, 0], [1, 1]));
    set('latest', state([1, 0, 0, 0], [1, 1]));
    set('snapshotStep', 300);
    fixture.detectChanges();
    expect(el.textContent).toContain('inspection only');
    expect(el.textContent).not.toContain('Select');
  });
});
