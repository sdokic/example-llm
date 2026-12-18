import { ComponentFixture, TestBed } from '@angular/core/testing';
import { BarItem, CandidateBars, percent } from './candidate-bars';

function make(inputs: Partial<Record<string, unknown>>): ComponentFixture<CandidateBars> {
  const f = TestBed.createComponent(CandidateBars);
  for (const [k, v] of Object.entries(inputs)) f.componentRef.setInput(k, v);
  f.detectChanges();
  return f;
}

const items: BarItem[] = [
  { tokenId: 10, display: ' girl', probability: 0.5, keptByTopK: true },
  { tokenId: 11, display: ' boy', probability: 0.25, keptByTopK: true },
  { tokenId: 12, display: ' cat', probability: 0.001, keptByTopK: false },
  { tokenId: 195, display: '\\xC3', probability: 0.0000001, keptByTopK: false, bytes: [195] },
];

describe('percent', () => {
  it('shows two decimals and a floor for tiny values', () => {
    expect(percent(0.3125)).toBe('31.25%');
    expect(percent(0)).toBe('0.00%');
    expect(percent(0.00001)).toBe('<0.01%');
    expect(percent(1)).toBe('100.00%');
  });
});

describe('CandidateBars', () => {
  it('has the value as text in every row, whatever the bar says', () => {
    const f = make({ items });
    const rows = Array.from((f.nativeElement as HTMLElement).querySelectorAll('[data-testid=bar-row]'));
    expect(rows.map((r) => r.querySelector('[data-testid=bar-value]')?.textContent)).toEqual(['50.00%', '25.00%', '0.10%', '<0.01%']);
    expect(rows[0].textContent).toContain('·girl');
    expect(rows[0].textContent).toContain('id 10');
  });

  it('draws bar widths from the probability and marks the chosen row with a word', () => {
    const f = make({ items, markedId: 11, markLabel: 'chosen' });
    const el = f.nativeElement as HTMLElement;
    const widths = Array.from(el.querySelectorAll<HTMLElement>('.bar-fill')).map((b) => b.style.width);
    expect(widths.slice(0, 2)).toEqual(['50%', '25%']);
    const marked = el.querySelectorAll('[data-testid=marked]');
    expect(marked.length).toBe(1);
    expect(marked[0].textContent).toBe('chosen');
  });

  it('says excluded by top-k and part of a character in words', () => {
    const f = make({ items });
    const el = f.nativeElement as HTMLElement;
    expect(el.querySelectorAll('[data-testid=excluded]').length).toBe(2);
    expect(el.textContent).toContain('part of a character');
  });

  it('shows the other tokens row only when it is given', () => {
    const without = make({ items });
    expect((without.nativeElement as HTMLElement).querySelector('[data-testid=other-row]')).toBeNull();
    const withOther = make({ items, other: 0.249 });
    expect((withOther.nativeElement as HTMLElement).querySelector('[data-testid=other-value]')?.textContent).toBe('24.90%');
  });

  it('offers a Pick button per row only when pickable, and emits the row', () => {
    const f = make({ items, pickable: true });
    const picked: BarItem[] = [];
    f.componentInstance.picked.subscribe((i) => picked.push(i));
    const buttons = (f.nativeElement as HTMLElement).querySelectorAll('button');
    expect(buttons.length).toBe(4);
    expect(buttons[1].getAttribute('aria-label')).toBe('Pick token ·boy, id 11');
    buttons[1].click();
    expect(picked.map((p) => p.tokenId)).toEqual([11]);

    expect((make({ items }).nativeElement as HTMLElement).querySelectorAll('button').length).toBe(0);
  });
});
