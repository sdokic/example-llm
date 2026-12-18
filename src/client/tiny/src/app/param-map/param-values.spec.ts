import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ParamTarget, ParamValues } from './param-values';

describe('ParamValues', () => {
  let fixture: ComponentFixture<ParamValues>;
  let el: HTMLElement;
  let picked: ParamTarget[];

  const q = <T extends Element>(s: string) => el.querySelector(s) as T;
  const type = (id: string, text: string) => {
    const input = q<HTMLInputElement>(id);
    input.value = text;
    input.dispatchEvent(new Event('input'));
    fixture.detectChanges();
  };
  const submit = () => {
    q<HTMLFormElement>('form').dispatchEvent(new Event('submit'));
    fixture.detectChanges();
  };

  beforeEach(() => {
    const big = new Float32Array(126);
    big.forEach((_, i) => (big[i] = i / 8));
    TestBed.configureTestingModule({ imports: [ParamValues] });
    fixture = TestBed.createComponent(ParamValues);
    fixture.componentRef.setInput('values', big);
    fixture.componentRef.setInput('tensors', [
      { name: 'big', shape: [30, 4], offset: 0 },
      { name: 'ln_f.gain', shape: [4], offset: 120 },
      { name: 'ln_f.bias', shape: [2], offset: 124 },
    ]);
    picked = [];
    fixture.componentInstance.select.subscribe((t) => picked.push(t));
    fixture.detectChanges();
    el = fixture.nativeElement;
  });

  it('renders at most 50 rows and reaches every parameter by paging', () => {
    expect(el.querySelectorAll('tbody tr').length).toBe(50);
    const next = Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.includes('Next page'))!;
    next.click();
    fixture.detectChanges();
    expect(el.querySelectorAll('tbody tr').length).toBe(50);
    next.click();
    fixture.detectChanges();
    expect(el.querySelectorAll('tbody tr').length).toBe(20);
    expect(next.disabled).toBeTrue();
  });

  it('shows index, coordinates and an exact value, and selects a row with a labelled action', () => {
    const row = el.querySelectorAll('tbody tr')[5];
    expect(row.textContent).toContain('0.625');
    const button = row.querySelector('button') as HTMLButtonElement;
    expect(button.getAttribute('aria-label')).toBe('Select big index 5');
    button.click();
    expect(picked).toEqual([{ tensor: 'big', index: 5 }]);
  });

  it('filters tensor names case-insensitively and says when nothing matches', () => {
    type('#pv-filter', 'LN_F.B');
    expect(Array.from(el.querySelectorAll('#pv-tensor option')).map((o) => o.textContent?.trim())).toEqual([
      'ln_f.bias',
    ]);
    expect(el.querySelectorAll('tbody tr').length).toBe(2);
    type('#pv-filter', 'nothing');
    expect(q('[data-testid=pv-empty]').textContent).toContain('No tensor matches');
    expect(picked).toEqual([]);
  });

  it('looks up a valid index, selects it and shows its page', () => {
    type('#pv-index', '77');
    submit();
    expect(picked).toEqual([{ tensor: 'big', index: 77 }]);
    expect(el.textContent).toContain('page 2 of 3');
  });

  it('rejects blank, fractional, negative and out-of-range lookups without selecting', () => {
    for (const bad of ['', '2.5', '-1', '120', 'x']) {
      type('#pv-index', bad);
      submit();
      expect(q('[data-testid=pv-index-error]').textContent?.trim()).withContext(bad).not.toBe('');
    }
    expect(picked).toEqual([]);
  });

  it('reports a selection that the page or filter hides and reveals it on request', () => {
    fixture.componentRef.setInput('selected', { tensor: 'big', index: 110 });
    fixture.detectChanges();
    expect(q('[data-testid=pv-selected]').textContent).toContain('not in the rows shown');
    type('#pv-filter', 'bias');
    expect(q('[data-testid=pv-selected]').textContent).toContain('Reveal selected');
    const reveal = Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.includes('Reveal'))!;
    reveal.click();
    fixture.detectChanges();
    expect(q<HTMLInputElement>('#pv-filter').value).toBe('');
    expect(q('[data-testid=pv-notice]').textContent).toContain('filter was cleared');
    expect(q('[data-testid=pv-selected]').textContent).not.toContain('Reveal');
    expect(el.querySelector('tr.table-active')).not.toBeNull();
  });
});
