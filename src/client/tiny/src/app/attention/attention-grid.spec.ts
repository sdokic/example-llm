import { ComponentFixture, TestBed } from '@angular/core/testing';
import { AttentionGrid } from './attention-grid';

describe('AttentionGrid', () => {
  let fixture: ComponentFixture<AttentionGrid>;
  let el: HTMLElement;
  const values = [1, 0, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4, 0.5]; // 3 x 3, row-major
  let selected: number[];

  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [AttentionGrid] }).compileComponents();
    fixture = TestBed.createComponent(AttentionGrid);
    fixture.componentRef.setInput('head', 0);
    fixture.componentRef.setInput('values', values);
    fixture.componentRef.setInput('size', 3);
    fixture.componentRef.setInput('labels', ['a', 'b', 'c']);
    selected = [];
    fixture.componentInstance.rowSelect.subscribe((r: number) => selected.push(r));
    fixture.detectChanges();
    el = fixture.nativeElement;
  });

  const cells = () => Array.from(el.querySelectorAll<SVGRectElement>('rect.attn-cell'));

  it('draws size x size cells, the visible ones as buttons and the future as masked', () => {
    expect(cells().length).toBe(6); // 3 + 2 + 1 visible cells
    expect(el.querySelectorAll('rect.attn-masked').length).toBe(3);
    expect(cells().every((c) => c.getAttribute('role') === 'button')).toBeTrue();
  });

  it('does not make masked cells focusable or clickable', () => {
    const masked = el.querySelector('rect.attn-masked')!;
    expect(masked.getAttribute('tabindex')).toBeNull();
    expect(masked.getAttribute('aria-hidden')).toBe('true');
  });

  it('gives exactly one cell a tab stop (roving tabindex)', () => {
    expect(cells().filter((c) => c.getAttribute('tabindex') === '0').length).toBe(1);
  });

  it('names each cell once, through its title, with characters, positions and a rounded value', () => {
    const cell = el.querySelector('[data-row="2"][data-col="1"]')!;
    expect(cell.getAttribute('aria-label')).toBeNull();
    expect(cell.querySelectorAll('title').length).toBe(1);
    const label = cell.querySelector('title')!.textContent!;
    expect(label).toContain("'c' (position 2)");
    expect(label).toContain("'b' (position 1)");
    expect(label).toContain('0.400'); // values[2 * 3 + 1]
  });

  it('emits the row when a cell is clicked or Enter is pressed', () => {
    el.querySelector<SVGRectElement>('[data-row="2"][data-col="0"]')!.dispatchEvent(new MouseEvent('click'));
    el.querySelector<SVGRectElement>('[data-row="1"][data-col="1"]')!.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter' }),
    );
    expect(selected).toEqual([2, 1]);
  });

  it('moves focus with the arrow keys and skips masked cells', () => {
    const start = el.querySelector<SVGRectElement>('[data-row="1"][data-col="1"]')!;
    start.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' })); // (1,2) is masked
    fixture.detectChanges();
    expect(start.getAttribute('tabindex')).toBe('0');
    start.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    fixture.detectChanges();
    expect(el.querySelector('[data-row="2"][data-col="1"]')!.getAttribute('tabindex')).toBe('0');
    expect(start.getAttribute('tabindex')).toBe('-1');
  });

  it('marks the selected row', () => {
    fixture.componentRef.setInput('selectedRow', 1);
    fixture.detectChanges();
    expect(el.querySelector('.attn-row-outline')).not.toBeNull();
    expect(cells().some((c) => c.hasAttribute('aria-pressed'))).toBeFalse();
    expect(el.querySelector('[data-row="1"][data-col="0"]')!.getAttribute('aria-current')).toBe('true');
    expect(el.querySelector('[data-row="1"][data-col="1"]')!.getAttribute('aria-current')).toBe('true');
    expect(el.querySelector('[data-row="2"][data-col="0"]')!.hasAttribute('aria-current')).toBeFalse();
  });

  it('links the grid to its summary text', () => {
    fixture.componentRef.setInput('describedBy', 'sum-0');
    fixture.detectChanges();
    expect(el.querySelector('svg')!.getAttribute('aria-describedby')).toBe('sum-0');
  });

  it('adds a stripe mark to negative scores only, so sign is not carried by color alone', () => {
    fixture.componentRef.setInput('mode', 'scores');
    fixture.componentRef.setInput('values', [-1, 0, 0, 1, 0.5, 0, 0, 0, 0]);
    fixture.detectChanges();
    expect(el.querySelectorAll('rect.attn-neg').length).toBe(1);
    expect(el.querySelector('pattern[id="neg-0"]')).not.toBeNull();
    fixture.componentRef.setInput('mode', 'weights');
    fixture.detectChanges();
    expect(el.querySelectorAll('rect.attn-neg').length).toBe(0);
  });

  it('keeps a minimum width so SVG text is not scaled below its size', () => {
    expect(el.querySelector<SVGElement>('svg')!.style.minWidth).not.toBe('');
  });

  it('colors scores by sign and weights as one direction', () => {
    fixture.componentRef.setInput('mode', 'scores');
    fixture.componentRef.setInput('values', [-1, 7.777, 0.5, 1, 0, 0, 0, 0, 0]);
    fixture.detectChanges();
    expect(el.querySelector('[data-row="0"][data-col="0"]')!.classList).toContain('neg');
    expect(el.querySelector('[data-row="1"][data-col="0"]')!.classList).toContain('pos');
  });
});
