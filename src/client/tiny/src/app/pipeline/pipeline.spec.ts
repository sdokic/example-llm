import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { STAGES } from '../stages';
import { StubApi } from '../testing/stub-api';
import { Pipeline } from './pipeline';
import { AttentionJump } from '../attention/attention-jump';

describe('Pipeline', () => {
  let fixture: ComponentFixture<Pipeline>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Pipeline],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    fixture = TestBed.createComponent(Pipeline);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;

  it('marks produced matrices as outputs and resets their role when reused as inputs', () => {
    const expected: Record<string, readonly string[]> = {
      embeddings: ['embedding_sum'], ln1: ['block0.ln1'],
      attention: ['block0.attn.head0.weights', 'block0.attn.head1.weights', 'block0.attn.concat', 'block0.attn.out'],
      resid1: ['block0.resid1'], ln2: ['block0.ln2'],
      ffn: ['block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out'],
      resid2: ['block0.resid2'], ln3: ['ln_f'], logits: ['logits'], probabilities: ['probabilities'],
    };
    for (const [stage, outputs] of Object.entries(expected)) {
      const index = STAGES.findIndex(s => s.id === stage);
      store.forward.set({ ...store.forward()!, trace: STAGES[index].trace.map(name =>
        ({ name, shape: [2, 2], values: [1, -2, 3, -4] })) });
      store.selectStage(index);
      fixture.detectChanges();
      const rows = Array.from(el.querySelectorAll('app-tensor-row'));
      expect(rows.length).withContext(stage).toBe(STAGES[index].trace.length);
      rows.forEach((row, i) => {
        const name = STAGES[index].trace[i];
        const produced = outputs.includes(name);
        expect(row.querySelector('.tensor-output') !== null).withContext(`${stage}: ${name}`).toBe(produced);
        expect(row.querySelector('figcaption')!.textContent!.includes('Output')).toBe(produced);
      });
    }
  });

  it('links concat inputs and final outputs to the projection, including repeated clicks', () => {
    store.selectStage(STAGES.findIndex((s) => s.id === 'attention'));
    const fwd = store.forward()!;
    store.forward.set({ ...fwd, trace: [...fwd.trace.filter((t) =>
      t.name !== 'block0.attn.concat' && t.name !== 'block0.attn.out'),
      { name: 'block0.attn.concat', shape: [2, 2], values: [1, 2, 3, 4] },
      { name: 'block0.attn.out', shape: [2, 2], values: [5, 6, 7, 8] }] });
    fixture.detectChanges();
    const opened = spyOn(fixture.componentInstance.attentionChosen, 'emit');
    const jump = TestBed.inject(AttentionJump);
    for (const tensor of ['block0.attn.concat', 'block0.attn.out'] as const) {
      const cell = el.querySelector<HTMLButtonElement>(`[data-projection-source="${tensor}"] button[data-index="1"]`)!;
      expect(cell.hasAttribute('aria-pressed')).toBeFalse();
      cell.click();
      const first = jump.request();
      expect(first).toEqual({ tensor, dimension: 1 });
      cell.click();
      expect(jump.request()).not.toBe(first);
    }
    expect(opened).toHaveBeenCalledTimes(4);
    store.selectStage(STAGES.findIndex((s) => s.id === 'resid1'));
    fixture.detectChanges();
    expect(el.querySelector('[data-projection-source]')).toBeNull();
  });

  for (const [stage, row, tag] of [
    ['embeddings', 'embedding_sum', 'app-embedding-panel'],
    ['ln1', 'block0.ln1', 'app-layer-norm-panel'],
    ['ln2', 'block0.ln2', 'app-layer-norm-panel'],
    ['ln3', 'ln_f', 'app-layer-norm-panel'],
    ['ffn', 'block0.ffn.pre', 'app-ffn-pre-panel'],
    ['ffn', 'block0.ffn.act', 'app-ffn-act-panel'],
    ['ffn', 'block0.ffn.out', 'app-ffn-out-panel'],
    ['logits', 'logits', 'app-logit-panel'],
    ['probabilities', 'probabilities', 'app-softmax-panel'],
  ]) it(`keeps the ${row} calculation open and updates it for another character`, async () => {
    store.forward.set({ ...store.forward()!, trace: [
      { name: row, shape: [2, 2], values: [1, 2, 3, 4] },
    ] });
    store.selectStage(STAGES.findIndex(s => s.id === stage));
    store.selectPosition(0);
    fixture.detectChanges();
    const cell = el.querySelectorAll<HTMLButtonElement>('button.cell')[1];
    cell.click();
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
    const region = el.querySelector('.calculation-panel');
    const calculation = el.querySelector(tag);
    expect(calculation).not.toBeNull();
    expect(el.querySelector('#calculation-title')!.textContent).toContain('position 0');
    expect(cell.title).toContain(': 2');

    store.selectPosition(1);
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(el.querySelector('.calculation-panel')).toBe(region);
    expect(el.querySelector(tag)).toBe(calculation);
    expect(el.querySelector('#calculation-title')!.textContent).toContain('position 1');
    expect(cell.getAttribute('aria-pressed')).toBe('true');
    expect(cell.title).toContain(': 4');
  });

  it('starts at the first stage and disables Back', () => {
    expect(el.textContent).toContain('Stage 1 of ' + STAGES.length);
    expect(button('Back').disabled).toBeTrue();
  });

  it('steps forward and back', () => {
    button('Next').click();
    fixture.detectChanges();
    expect(store.stageIndex()).toBe(1);
    expect(el.textContent).toContain('Stage 2 of');
    button('Back').click();
    fixture.detectChanges();
    expect(store.stageIndex()).toBe(0);
  });

  it('selecting a stage sets the tensors to highlight in the parameter map', () => {
    button('Embeddings').click();
    fixture.detectChanges();
    expect([...store.highlight()]).toEqual(['tok_emb', 'pos_emb']);
  });

  it('shows rows for the chosen position', () => {
    store.selectStage(1);
    fixture.detectChanges();
    expect(el.querySelectorAll('app-tensor-row').length).toBe(3);
    expect(el.textContent).toContain('embedding_sum');
    const sumCells = el.querySelectorAll('app-tensor-row')[2].querySelectorAll('.cell');
    expect(sumCells.length).toBe(2);
    expect(sumCells[0].getAttribute('title')).toContain('-0.2'); // position 1 row
  });

  it('changes the rows when another position is chosen', () => {
    store.selectStage(3); // attention
    store.selectPosition(0);
    fixture.detectChanges();
    const first = el.querySelectorAll('app-tensor-row')[0].querySelectorAll('li');
    expect(first.length).toBe(1); // position 0 only sees itself
    store.selectPosition(1);
    fixture.detectChanges();
    expect(el.querySelectorAll('app-tensor-row')[0].querySelectorAll('li').length).toBe(2);
  });

  for (const stage of ['resid1', 'resid2']) {
    it(`shows both operands and the server sum by dimension for ${stage}`, () => {
      const fwd = store.forward()!;
      store.forward.set({
        ...fwd,
        trace: [
          ...fwd.trace.filter((t) => t.name !== 'embedding_sum'),
          { name: 'embedding_sum', shape: [2, 2], values: [1, -2, 3, -4] },
          { name: 'block0.attn.out', shape: [2, 2], values: [0.25, 0.5, 0.75, 1] },
          { name: 'block0.resid1', shape: [2, 2], values: [1.25, -1.5, 3.75, -3] },
          { name: 'block0.ffn.out', shape: [2, 2], values: [-0.5, 1, -1.25, 2] },
          { name: 'block0.resid2', shape: [2, 2], values: [0.75, -0.5, 2.5, -1] },
        ],
      });
      store.selectStage(STAGES.findIndex((s) => s.id === stage));
      store.selectPosition(0);
      fixture.detectChanges();

      const section = el.querySelector('section')!;
      expect(el.querySelector('table')).toBeNull();
      const values = () =>
        Array.from(section.querySelectorAll('li.cell')).map((c) =>
          c.querySelector('span:last-child')?.textContent?.trim());
      expect(section.querySelectorAll('app-tensor-row').length).toBe(3);
      const captions = Array.from(section.querySelectorAll('figcaption')).map((c) => c.textContent);
      expect(captions[1]).toContain('+');
      expect(captions[2]).toContain('=');
      expect(captions[0]).toContain(stage === 'resid1' ? 'Block input' : 'First residual vector');
      expect(values()).toEqual(stage === 'resid1'
        ? ['1.000', '-2.000', '0.250', '0.500', '1.250', '-1.500']
        : ['1.250', '-1.500', '-0.500', '1.000', '0.750', '-0.500']);

      store.selectPosition(1);
      fixture.detectChanges();
      expect(values()).toEqual(stage === 'resid1'
        ? ['3.000', '-4.000', '0.750', '1.000', '3.750', '-3.000']
        : ['3.750', '-3.000', '-1.250', '2.000', '2.500', '-1.000']);
      const cell = section.querySelector('li.cell')!;
      expect((cell as HTMLElement).tabIndex).toBe(0);
      expect(cell.getAttribute('title')).toContain(stage === 'resid1' ? ': 3' : ': 3.75');
    });
  }

  for (const [id, row] of [['ln1', 'block0.ln1'], ['ln2', 'block0.ln2'], ['ln3', 'ln_f']]) describe(`${row} selection`, () => {
    beforeEach(() => {
      store.forward.set({
        ...store.forward()!,
        trace: [
          { name: row, shape: [2, 2], values: [1, 2, 3, 4] },
          ...(row === 'ln_f' ? [{ name: 'block0.resid2', shape: [2, 2], values: [5, 6, 7, 8] }, { name: 'logits', shape: [2, 4], values: [1, 2, 3, 4, 5, 6, 7, 8] }] : []),
        ],
      });
      store.selectStage(STAGES.findIndex((s) => s.id === id));
      fixture.detectChanges();
    });

    // The first row with buttons is the LayerNorm output; logits come after it.
    const cells = () => Array.from(
      el.querySelector('app-tensor-row:has(button.cell)')?.querySelectorAll<HTMLButtonElement>('button.cell') ?? []);
    const panel = () => el.querySelector('app-layer-norm-panel');
    const choose = async (i: number) => {
      cells()[i].click();
      fixture.detectChanges();
      await fixture.whenStable();
      fixture.detectChanges();
    };

    it('opens in the calculation region and closes on a second click or Escape', async () => {
      expect(cells().length).toBe(2);
      expect(panel()).toBeNull();
      await choose(1);
      expect(cells()[1].getAttribute('aria-pressed')).toBe('true');
      expect(el.querySelector('#calculation-title')!.textContent).toContain(row);
      await choose(1);
      expect(panel()).toBeNull();
      await choose(0);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });

    it('leaves other rows plain', () => {
      // Only the ln_f row is selectable on LayerNorm 3; block0.resid2 is its plain input.
      expect(el.querySelectorAll('li.cell').length).toBe(row === 'ln_f' ? 2 : 0);
      if (row === 'ln_f') {
        expect(el.querySelector('app-tensor-row')!.textContent).toContain('block0.resid2');
        expect(el.querySelector('app-tensor-row')!.querySelector('button.cell')).toBeNull();
      }
    });

    it('names the selection and restores focus on Close', async () => {
      await choose(1);
      const origin = cells()[1];
      origin.focus();
      const title = el.querySelector('#calculation-title')!.textContent!;
      expect(title).toContain(row);
      expect(title).toContain(row === 'logits' ? 'token b (ID 1)' : 'dimension 1');
      expect(title).toContain('position ' + store.position());
      expect(el.querySelector('.calculation-panel')!.getAttribute('aria-labelledby')).toBe('calculation-title');
      const close = button('Close');
      close.focus();
      close.click();
      fixture.detectChanges();
      expect(panel()).toBeNull();
      expect(document.activeElement).toBe(origin);
    });

    for (const change of ['prompt', 'trace']) {
      it(`clears the calculation when ${change} changes`, async () => {
        await choose(0);
        expect(panel()).not.toBeNull();
        if (change === 'prompt') store.text.set('a');
        if (change === 'trace') store.forward.set({ ...store.forward()! });
        fixture.detectChanges();
        expect(panel()).toBeNull();
        expect(el.querySelector('.calculation-panel')).toBeNull();
      });
    }

    it('clears when the stage changes', async () => {
      await choose(0);
      store.selectStage(0);
      fixture.detectChanges();
      store.selectStage(STAGES.findIndex((s) => s.id === id));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });
  });

  describe('probabilities selection', () => {
    beforeEach(() => {
      store.forward.set({
        ...store.forward()!,
        trace: [
          { name: 'logits', shape: [2, 4], values: [1, 2, 3, 4, 5, 6, 7, 8] },
          { name: 'probabilities', shape: [2, 4], values: [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1] },
        ],
      });
      store.selectStage(STAGES.findIndex((s) => s.id === 'probabilities'));
      fixture.detectChanges();
    });

    const cells = () => Array.from(el.querySelectorAll<HTMLButtonElement>('button.cell'));
    const panel = () => el.querySelector('app-softmax-panel');
    const choose = async (i: number) => {
      cells()[i].click();
      fixture.detectChanges();
      await fixture.whenStable();
      fixture.detectChanges();
    };

    it('refreshes the displayed calculation values when a different character is inspected', async () => {
      store.selectPosition(0);
      await choose(1);
      const original = panel();
      const steps = () => el.querySelector('[data-testid="softmax-steps"]')!;
      expect(steps().querySelector('li')!.textContent).toContain('logit of b = 2.000');
      expect(steps().querySelector('strong')!.textContent).toBe('0.2000');
      store.selectPosition(1);
      fixture.detectChanges();
      expect(panel()).toBe(original);
      expect(steps().querySelector('li')!.textContent).toContain('logit of b = 6.000');
      expect(steps().querySelector('strong')!.textContent).toBe('0.3000');
      expect(el.querySelector('#calculation-title')!.textContent).toContain('position 1');
    });

    it('shows the logits first and makes only the probabilities selectable', () => {
      expect(el.querySelector('app-tensor-row')!.textContent).toContain('logits');
      expect(el.querySelector('app-tensor-row')!.querySelector('button.cell')).toBeNull();
      expect(cells().length).toBe(4);
      expect(panel()).toBeNull();
    });

    it('opens in the calculation region and closes on a second click or Escape', async () => {
      await choose(1);
      expect(cells()[1].getAttribute('aria-pressed')).toBe('true');
      expect(el.querySelector('#calculation-title')!.textContent).toContain('probabilities');
      await choose(1);
      expect(panel()).toBeNull();
      await choose(0);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });

    it('clears when the stage changes', async () => {
      await choose(0);
      store.selectStage(0);
      fixture.detectChanges();
      store.selectStage(STAGES.findIndex((s) => s.id === 'probabilities'));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });
  });

  describe('block0.ffn.pre selection', () => {
    beforeEach(() => {
      store.forward.set({
        ...store.forward()!,
        trace: [
          { name: 'block0.ln2', shape: [2, 2], values: [1, 2, 3, 4] },
          { name: 'block0.ffn.pre', shape: [2, 3], values: [1, 2, 3, 4, 5, 6] },
          { name: 'block0.ffn.act', shape: [2, 3], values: [1, 2, 3, 4, 5, 6] },
        ],
      });
      store.selectStage(STAGES.findIndex((s) => s.id === 'ffn'));
      store.selectPosition(0);
      fixture.detectChanges();
    });

    const cells = () => Array.from(el.querySelectorAll<HTMLButtonElement>('button.cell'));
    const actPanel = () => el.querySelector('app-ffn-act-panel');
    const panel = () => el.querySelector('app-ffn-pre-panel');
    const choose = async (i: number) => {
      cells()[i].click();
      fixture.detectChanges();
      await fixture.whenStable();
      fixture.detectChanges();
    };

    it('makes only the pre and act rows selectable', () => {
      expect(cells().length).toBe(6);
      expect(el.querySelectorAll('li.cell').length).toBe(2);
      expect(panel()).toBeNull();
    });

    it('opens in the calculation region and closes on a second click or Escape', async () => {
      await choose(1);
      expect(cells()[1].getAttribute('aria-pressed')).toBe('true');
      expect(el.querySelector('#calculation-title')!.textContent).toContain('block0.ffn.pre');
      await choose(1);
      expect(panel()).toBeNull();
      await choose(2);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });

    it('replaces the pre panel with the act panel and closes on Escape', async () => {
      await choose(1);
      await choose(3);
      expect(panel()).toBeNull();
      expect(actPanel()).not.toBeNull();
      expect(el.querySelector('#calculation-title')!.textContent).toContain('block0.ffn.act');
      expect(el.querySelectorAll('.calculation-panel').length).toBe(1);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      fixture.detectChanges();
      expect(panel()).toBeNull();
      expect(actPanel()).toBeNull();
    });

    it('opens for the first value and clears when the stage changes', async () => {
      await choose(0);
      expect(panel()).not.toBeNull();
      store.selectStage(0);
      fixture.detectChanges();
      store.selectStage(STAGES.findIndex((s) => s.id === 'ffn'));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });
  });

  for (const [stage, input, output] of [
    ['ln1', 'embedding_sum', 'block0.ln1'],
    ['ln2', 'block0.resid1', 'block0.ln2'],
  ]) it(`shows ${input} as the plain input of ${output}`, () => {
    store.forward.set({
      ...store.forward()!,
      trace: [
        { name: input, shape: [2, 2], values: [1, 2, 3, 4] },
        { name: output, shape: [2, 2], values: [5, 6, 7, 8] },
      ],
    });
    store.selectStage(STAGES.findIndex((s) => s.id === stage));
    fixture.detectChanges();
    const rows = el.querySelectorAll('app-tensor-row');
    expect(rows.length).toBe(2);
    expect(rows[0].textContent).toContain(input);
    expect(rows[0].querySelector('button.cell')).toBeNull();
    expect(rows[1].querySelectorAll('button.cell').length).toBe(2);
  });

  for (const [id, row, tag] of [
    ['embeddings', 'embedding_sum', 'app-embedding-panel'],
    ['ffn', 'block0.ffn.out', 'app-ffn-out-panel'],
    ['logits', 'logits', 'app-logit-panel'],
  ]) describe(`${row} selection (case 052)`, () => {
    const show = (stage: string) => {
      store.selectStage(STAGES.findIndex((s) => s.id === stage));
      fixture.detectChanges();
    };
    beforeEach(() => {
      store.forward.set({ ...store.forward()!, trace: [{ name: row, shape: [2, 2], values: [1, 2, 3, 4] }] });
      show(id);
    });

    const cells = () => Array.from(el.querySelectorAll<HTMLButtonElement>('button.cell'));
    const panel = () => el.querySelector(tag);
    const choose = async (i: number) => {
      cells()[i].click();
      fixture.detectChanges();
      await fixture.whenStable();
      fixture.detectChanges();
    };

    it('shows a hint, opens in the calculation region and closes on a second click or Escape', async () => {
      expect(el.textContent).toContain(`${row} value to see how it was calculated`);
      await choose(1);
      expect(cells()[1].getAttribute('aria-pressed')).toBe('true');
      expect(el.querySelector('#calculation-title')!.textContent).toContain(row);
      await choose(1);
      expect(panel()).toBeNull();
      await choose(0);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      fixture.detectChanges();
      expect(panel()).toBeNull();
    });

    it('names the selection and restores focus on Close', async () => {
      await choose(1);
      const origin = cells()[1];
      origin.focus();
      const title = el.querySelector('#calculation-title')!.textContent!;
      expect(title).toContain(row);
      expect(title).toContain(row === 'logits' ? 'token b (ID 1)' : 'dimension 1');
      expect(title).toContain('position ' + store.position());
      expect(el.querySelector('.calculation-panel')!.getAttribute('aria-labelledby')).toBe('calculation-title');
      const close = button('Close');
      close.focus();
      close.click();
      fixture.detectChanges();
      expect(panel()).toBeNull();
      expect(document.activeElement).toBe(origin);
    });

    for (const change of ['prompt', 'trace']) {
      it(`clears the calculation when ${change} changes`, async () => {
        await choose(0);
        expect(panel()).not.toBeNull();
        if (change === 'prompt') store.text.set('a');
        if (change === 'trace') store.forward.set({ ...store.forward()! });
        fixture.detectChanges();
        expect(panel()).toBeNull();
        expect(el.querySelector('.calculation-panel')).toBeNull();
      });
    }

    it('clears when the stage changes', async () => {
      await choose(0);
      show('tokens');
      show(id);
      expect(panel()).toBeNull();
    });

    it('stays plain on the other stage that shows it', () => {
      show({ embeddings: 'resid1', ffn: 'resid2', logits: 'probabilities' }[id]!);
      expect(cells().length).toBe(0);
      expect(el.textContent).not.toContain(`${row} value to see`);
    });
  });
});
