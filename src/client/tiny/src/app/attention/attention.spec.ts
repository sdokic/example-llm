import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { Attention } from './attention';

describe('Attention', () => {
  let fixture: ComponentFixture<Attention>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Attention],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    fixture = TestBed.createComponent(Attention);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;

  it('draws one grid per head, with the head count taken from the model', () => {
    expect(el.querySelectorAll('app-attention-grid').length).toBe(MODEL.config.heads);
  });

  it('loads the arc diagrams between the heatmaps and the tables', async () => {
    await import('./attention-arcs');
    // The component creates the diagrams after its own import resolves, which can be a moment later.
    for (let i = 0; i < 100 && !el.querySelector('[data-testid="attn-arcs"]'); i++) {
      await new Promise((resolve) => setTimeout(resolve, 10));
      fixture.detectChanges();
    }
    const arcs = el.querySelector('[data-testid="attn-arcs"]')!;
    const follows = (x: Node, y: Node) => !!(x.compareDocumentPosition(y) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(follows(el.querySelector('app-attention-grid')!, arcs)).toBeTrue();
    expect(follows(arcs, el.querySelector('table.attn-table')!)).toBeTrue();
  });

  it('says which values are shown and switches between weights and scores', () => {
    expect(el.textContent).toContain('attention weights');
    expect(button('Weights').getAttribute('aria-pressed')).toBe('true');
    button('Scores').click();
    fixture.detectChanges();
    expect(el.textContent).toContain('scaled scores');
    expect(button('Scores').getAttribute('aria-pressed')).toBe('true');
    const label = el.querySelector('[data-row="1"][data-col="0"]')!.querySelector('title')!.textContent!;
    expect(label).toContain('Scaled score -0.250 (negative)');
    expect(el.querySelector('[data-testid="attn-legend"]')!.textContent).toContain('negative');
  });

  it('summarizes the selected position per head and updates it when the position changes', () => {
    store.selectPosition(1);
    fixture.detectChanges();
    const first = Array.from(el.querySelectorAll('[data-testid="attn-summary"]')).map((e) => e.textContent!);
    expect(first.length).toBe(MODEL.config.heads);
    expect(first[0]).not.toContain('Head');
    expect(first[0]).toContain('position 1');
    expect(first[0]).toContain('strongest at');
    store.selectPosition(0);
    fixture.detectChanges();
    expect(el.querySelector('[data-testid="attn-summary"]')!.textContent).toContain('can only look at itself');
    expect(el.querySelector('app-attention-grid svg')!.getAttribute('aria-describedby')).toBe('attn-summary-0');
  });

  it('never shows the finite value above the diagonal in the scores view', () => {
    button('Scores').click();
    fixture.detectChanges();
    expect(el.querySelector('svg')!.innerHTML).not.toContain('7.777');
    expect(el.querySelectorAll('rect.attn-masked').length).toBe(1);
  });

  it('shows the server values in the table, without renormalizing', () => {
    const weights = FORWARD.trace.find((t) => t.name === 'block0.attn.head0.weights')!.values;
    const rows = Array.from(el.querySelectorAll('table.attn-table tbody tr'));
    expect(rows.length).toBe(2);
    const cells = (r: Element) => Array.from(r.querySelectorAll('td')).map((c) => c.textContent!.trim());
    expect(cells(rows[0])).toEqual([weights[0].toFixed(3), 'masked']);
    expect(cells(rows[1])).toEqual([weights[2].toFixed(3), weights[3].toFixed(3)]);
  });

  describe('table stages', () => {
    const rows = () =>
      Array.from(el.querySelectorAll('table.attn-table tbody tr')).map((r) =>
        Array.from(r.querySelectorAll('td')).map((c) => c.textContent!.trim()),
      );
    const choose = (name: string) => {
      button(name).click();
      fixture.detectChanges();
    };

    it('starts with Softmax', () => {
      expect(button('Softmax').getAttribute('aria-pressed')).toBe('true');
      expect(rows()[0]).toEqual(['1.000', 'masked']);
    });

    it('shows every raw score', () => {
      choose('Raw scores');
      expect(rows()).toEqual([['0.500', '7.777'], ['-0.250', '0.750']]);
      expect(el.querySelector('table.attn-table caption')!.textContent).toContain('Raw scores');
    });

    it('shows minus infinity above the diagonal after the causal mask', () => {
      choose('Causal mask');
      expect(rows()).toEqual([['0.500', '−∞'], ['-0.250', '0.750']]);
    });

    it('keeps the same cell selected in every stage, and a second click closes it', () => {
      const cellButton = () => el.querySelectorAll<HTMLButtonElement>('table.attn-table tbody button')[1];
      choose('Raw scores');
      cellButton().click();
      fixture.detectChanges();
      for (const name of ['Raw scores', 'Causal mask', 'Softmax']) {
        choose(name);
        const cell = cellButton();
        expect(cell.getAttribute('aria-pressed')).withContext(name).toBe('true');
        expect(el.querySelector('[data-testid="score-masked"]')).withContext(name).not.toBeNull();
      }
      cellButton().click();
      fixture.detectChanges();
      expect(cellButton().getAttribute('aria-pressed')).toBe('false');
      expect(el.querySelector('[data-testid="score-masked"]')).toBeNull();
    });

    it('is independent of the heatmap switch and survives a prompt change', async () => {
      choose('Causal mask');
      choose('Scores');
      await store.setText('ab', true);
      fixture.detectChanges();
      expect(button('Causal mask').getAttribute('aria-pressed')).toBe('true');
      expect(rows()[0]).toEqual(['0.500', '−∞']);
    });
  });

  it('shows the tables without a toggle', () => {
    expect(el.querySelector('table.attn-table')).not.toBeNull();
    expect(el.querySelector('details table.attn-table')).toBeNull();
  });

  it('sets the shared position when a cell is clicked, and marks the current position', () => {
    el.querySelector<SVGRectElement>('[data-row="0"][data-col="0"]')!.dispatchEvent(new MouseEvent('click'));
    fixture.detectChanges();
    expect(store.position()).toBe(0);
    expect(el.querySelector('tr.table-active th')!.textContent).toContain('a0');
    store.selectPosition(1);
    fixture.detectChanges();
    expect(el.querySelector('tr.table-active th')!.textContent).toContain('b1');
  });

  it('shows an ablated head as empty with a label, and brings the grid back when the change is removed', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    fixture.detectChanges();
    expect(el.querySelector('app-attention-grid')).toBeNull();
    expect(el.querySelector('.badge')!.textContent).toContain('ablated');
    expect(el.querySelector('.attn-ablated')!.textContent).toContain('switched off');

    await store.removeModification(0);
    fixture.detectChanges();
    expect(el.querySelector('app-attention-grid')).not.toBeNull();
    expect(el.querySelector('.badge')).toBeNull();
  });

  it('asks for text when there is no forward pass', async () => {
    await store.setText('');
    fixture.detectChanges();
    expect(el.querySelector('app-attention-grid')).toBeNull();
    expect(el.textContent).toContain('Enter some text');
  });

  describe('score explanation', () => {
    const live = () => el.querySelector('[data-testid="score-live"]');
    const click = (row: number, col: number) =>
      (el.querySelector(`[data-row="${row}"][data-col="${col}"]`) as SVGElement).dispatchEvent(new Event('click'));

    it('shows nothing until a cell is selected', () => {
      expect(el.querySelector('[data-testid="score-explain"]')).toBeNull();
    });

    it('explains the clicked grid cell from the trace and checks it against the score', () => {
      click(1, 0);
      fixture.detectChanges();
      // Fixture: q1 = [0.5, -1], k0 = [0.5, 0.25]. The fixture score is a stub, so only the shown inputs are asserted.
      expect(el.querySelector('[data-testid="score-q"]')!.textContent).toContain('0.500, −1.000');
      expect(el.querySelector('[data-testid="score-k"]')!.textContent).toContain('0.500, 0.250');
      expect(el.querySelectorAll('[data-testid="score-terms"] tbody tr').length).toBe(MODEL.config.headSize);
      expect(el.querySelector('[data-testid="score-check"]')).not.toBeNull();
      expect(live()!.textContent).toContain('Head 0, b1 looking at a0');
    });

    it('closes the calculation when the selected table cell is clicked again', () => {
      const cell = () => el.querySelectorAll<HTMLButtonElement>('.attn-table tbody button')[0];
      cell().click();
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-explain"]')).not.toBeNull();
      cell().click();
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-explain"]')).toBeNull();
      expect(cell().getAttribute('aria-pressed')).toBe('false');
    });

    it('selects with Enter on the focused grid cell', () => {
      const cell = el.querySelector('[data-row="1"][data-col="1"]') as SVGElement;
      cell.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-explain"]')).not.toBeNull();
      expect(cell.getAttribute('aria-pressed')).toBe('true');
    });

    it('explains a masked table cell without a calculation', () => {
      const masked = Array.from(el.querySelectorAll('.attn-table button')).find(
        (b) => b.textContent?.trim() === 'masked',
      ) as HTMLButtonElement;
      masked.click();
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-masked"]')).not.toBeNull();
      expect(el.querySelector('[data-testid="score-terms"]')).toBeNull();
    });

    it('clears when the selected cell no longer exists', () => {
      click(1, 1);
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-explain"]')).not.toBeNull();
      (fixture.componentInstance as unknown as { selectedCell: { set(v: unknown): void } }).selectedCell.set({
        head: 0,
        row: 9,
        col: 0,
      });
      fixture.detectChanges();
      expect(el.querySelector('[data-testid="score-explain"]')).toBeNull();
    });
  });
});
