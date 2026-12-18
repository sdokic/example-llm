import { TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { STAGES } from '../stages';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { FlowGraph } from './flow-graph';
import { FlowDiagram } from './flow-diagram';
import { flowNetwork, pathToWinner } from './flow-network';

describe('FlowGraph', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FlowGraph],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
  });

  async function create() {
    const store = TestBed.inject(ModelStore);
    await store.load();
    const fixture = TestBed.createComponent(FlowGraph);
    fixture.detectChanges();
    const root: HTMLElement = fixture.nativeElement;
    const choose = (i: number) => {
      root.querySelectorAll<HTMLButtonElement>('[aria-label="Reading character"] button')[i].click();
      fixture.detectChanges();
    };
    return { store, fixture, root, choose };
  }

  const text = (el: Element | null) => el?.textContent?.replace(/\s+/g, ' ').trim() ?? '';

  it('lists every step in forward order', async () => {
    const { root } = await create();
    expect(Array.from(root.querySelectorAll('[data-step]'), (el) => el.getAttribute('data-step'))).toEqual([
      'Embeddings', 'LayerNorm 1', 'Attention', 'Join the heads', 'Residual 1', 'LayerNorm 2',
      'Feed-forward: expand', 'Feed-forward: GELU', 'Feed-forward: project back', 'Residual 2',
      'LayerNorm 3', 'Logits', 'Probabilities',
    ]);
  });

  it('follows the chosen character, with only it and earlier characters as attention sources', async () => {
    const { store, root, choose } = await create();
    const sum = () => text(root.querySelector('[data-line="embedding_sum"]'));
    expect(root.querySelectorAll('[data-source]').length).toBe(2);
    expect(text(root.querySelectorAll('[data-source] .weight')[1])).toBe('75.0%');
    expect(sum()).toContain('-0.20');
    expect(text(root.querySelector('.answer-char'))).toBe('a');

    choose(0);
    expect(store.position()).toBe(0);
    expect(root.querySelectorAll('[data-source]').length).toBe(1);
    expect(sum()).toContain('0.60');
    expect(text(root.querySelector('.answer-char'))).toBe('.');
    expect(text(root.querySelector('.cell.winner'))).toContain('40.0%');

    const steps = root.querySelector('.steps');
    choose(0);
    expect(root.querySelector('.steps')).not.toBe(steps);
  });

  it('opens the matching pipeline stage', async () => {
    const { store, root } = await create();
    root.querySelector<HTMLButtonElement>('[aria-label="Open Residual 2 in the pipeline"]')!.click();
    expect(STAGES[store.stageIndex()].id).toBe('resid2');
  });

  it('marks retained values as outdated and disables characters while updating', async () => {
    const { store, fixture, root } = await create();
    store.forwardUpdating.set(true);
    fixture.detectChanges();
    expect(root.querySelector('section')?.getAttribute('aria-busy')).toBe('true');
    expect(root.querySelector('[data-outdated]')).not.toBeNull();
    const buttons = root.querySelectorAll<HTMLButtonElement>('[aria-label="Reading character"] button');
    expect(Array.from(buttons).every((button) => button.disabled)).toBeTrue();
  });

  it('draws the network and marks the most likely character', async () => {
    const trace = [
      'embedding_sum', 'block0.ln1', 'block0.attn.concat', 'block0.attn.out', 'block0.resid1', 'block0.ln2',
      'block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out', 'block0.resid2', 'ln_f',
    ].map((name) => ({ name, shape: [1, 2], values: [1, -1] }));
    trace.push(
      { name: 'block0.attn.head0.q', shape: [1, 2], values: [1, -1] },
      { name: 'block0.attn.head0.weights', shape: [1, 1], values: [1] },
      { name: 'logits', shape: [1, 3], values: [0, 2, 1] },
      { name: 'probabilities', shape: [1, 3], values: [0.1, 0.6, 0.3] },
    );
    const weights = ['block0.attn.wq', 'block0.attn.wo', 'block0.ffn.w1', 'block0.ffn.w2', 'block0.ffn.b1', 'block0.ffn.b2', 'tok_emb'].map((name) =>
      ({ name, shape: [3, 2], values: [1, -2, 3, -4, 5, -6] }));
    const net = flowNetwork(trace, weights, 0, 1, ['a'], ['a', 'b', 'c'])!;
    expect(net.columns.length).toBe(15);
    expect(net.winner.id).toBe('probabilities:1');
    const logits = net.columns.find((c) => c.id === 'logits')!;
    expect(logits.lines.filter((l) => l.lead).map((l) => l.to.id)).toEqual(['logits:1', 'logits:1']);
    // tok_emb row 1 is [3, -4].
    expect(logits.lines.filter((l) => l.lead).map((l) => l.negative)).toEqual([false, true]);
    const path = pathToWinner(net, 'embedding_sum:0');
    expect(path.nodes.has('block0.ln1:0')).toBeTrue();
    expect(path.nodes.has('block0.ln1:1')).toBeFalse();
    expect([...path.nodes].filter((id) => id.startsWith('probabilities:'))).toEqual(['probabilities:1']);
    expect([...path.lines].filter((l) => l.to.id.startsWith('logits:')).every((l) => l.to.id === 'logits:1')).toBeTrue();
    expect(path.shortcuts.map((c) => c.from.id)).toContain('embedding_sum:0');
    expect(path.shortcuts.map((c) => c.from.id)).not.toContain('embedding_sum:1');

    const diagram = TestBed.createComponent(FlowDiagram);
    diagram.componentRef.setInput('net', net);
    diagram.detectChanges();
    const root: HTMLElement = diagram.nativeElement;
    const press = () => {
      root.querySelector('[data-node="embedding_sum:0"]')!.dispatchEvent(new MouseEvent('click'));
      diagram.detectChanges();
    };
    press();
    expect(root.querySelectorAll('line.on').length).toBe(path.lines.size);
    expect(root.querySelectorAll('line.off').length).toBeGreaterThan(0);
    press();
    expect(root.querySelectorAll('line.on, line.off').length).toBe(0);

    expect(flowNetwork(trace.slice(1), weights, 0, 1, ['a'], ['a', 'b', 'c'])).toBeNull();
  });

  // Two values per column. Every weighted target is 1 * w[0] - 1 * w[1] for the identity-like weights below.
  function small(logits: number[]) {
    const trace = [
      'embedding_sum', 'block0.ln1', 'block0.attn.concat', 'block0.attn.out', 'block0.resid1', 'block0.ln2',
      'block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out', 'block0.resid2', 'ln_f',
    ].map((name) => ({ name, shape: [1, 2], values: [1, -1] }));
    trace.push(
      { name: 'block0.attn.head0.q', shape: [1, 2], values: [1, -1] },
      { name: 'block0.attn.head0.weights', shape: [1, 1], values: [1] },
      { name: 'logits', shape: [1, 2], values: logits },
      { name: 'probabilities', shape: [1, 2], values: [0.7, 0.3] },
    );
    const weights = ['block0.attn.wq', 'block0.attn.wo', 'block0.ffn.w1', 'block0.ffn.w2', 'tok_emb']
      .map((name) => ({ name, shape: [2, 2], values: [1, 0, 0, 1] }));
    weights.push(...['block0.ffn.b1', 'block0.ffn.b2'].map((name) => ({ name, shape: [2], values: [0, 0] })));
    return flowNetwork(trace, weights, 0, 1, ['a'], ['a', 'b'])!;
  }

  it('computes contributions and checks their sums against the trace', () => {
    const net = small([1, -1]);
    expect(net.mismatched).toEqual([]);
    const lines = net.columns.find((c) => c.id === 'logits')!.lines;
    const negativeInput = lines.find((l) => l.from.id === 'ln_f:1' && l.to.id === 'logits:1')!;
    expect(negativeInput.negative).toBeFalse();
    expect(negativeInput.term!.contribution).toBe(-1);
    expect(negativeInput.term!.width).toBe(2.5);
    expect(small([1, 5]).mismatched).toEqual(['Logits']);
  });

  it('previews direct links, keeps a selection with its terms and moves with the arrow keys', () => {
    const diagram = TestBed.createComponent(FlowDiagram);
    diagram.componentRef.setInput('net', small([1, -1]));
    diagram.detectChanges();
    const root: HTMLElement = diagram.nativeElement;
    document.body.appendChild(root);
    const node = (id: string) => root.querySelector<SVGElement>(`[data-node="${id}"]`)!;
    const send = (id: string, event: Event) => {
      node(id).dispatchEvent(event);
      diagram.detectChanges();
    };
    const lit = () => root.querySelectorAll('line.on').length;

    expect(root.querySelectorAll('[tabindex="0"]').length).toBe(1);
    send('ln_f:0', new MouseEvent('mouseenter'));
    expect(lit()).toBe(3); // one step in, two weights out
    send('ln_f:0', new MouseEvent('mouseleave'));
    expect(lit()).toBe(0);

    send('logits:1', new MouseEvent('click'));
    send('logits:1', new MouseEvent('mouseleave'));
    expect(lit()).toBe(3);
    expect(root.querySelector('[data-testid="flow-detail"]')!.textContent).toContain('Logits [ b ]');
    expect(root.querySelectorAll('tbody tr').length).toBe(2);
    expect(root.querySelector('tbody th')!.textContent).toContain('LayerNorm 3 [ 1 ]');
    send('logits:1', new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(lit()).toBe(0);
    expect(root.querySelector('[data-testid="flow-detail"]')).toBeNull();

    node('embedding_sum:0').focus();
    send('embedding_sum:0', new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    expect(document.activeElement).toBe(node('block0.ln1:0'));
    send('block0.ln1:0', new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(document.activeElement).toBe(node('block0.ln1:0'));
    expect(node('block0.ln1:0').getAttribute('aria-pressed')).toBe('true');
    root.remove();
  });

  it('labels heads and nodes and opens the stage of a selected node', () => {
    const net = small([1, -1]);
    expect(net.columns.map((c) => c.stage)).toEqual([
      'embeddings', 'ln1', 'attention', 'attention', 'attention', 'attention', 'resid1', 'ln2', 'ffn', 'ffn', 'ffn',
      'resid2', 'ln3', 'logits', 'probabilities',
    ]);
    expect(net.columns.every((c) => STAGES.some((s) => s.id === c.stage))).toBeTrue();
    const diagram = TestBed.createComponent(FlowDiagram);
    diagram.componentRef.setInput('net', net);
    const opened: string[] = [];
    diagram.componentInstance.open.subscribe((stage) => opened.push(stage));
    diagram.detectChanges();
    const root: HTMLElement = diagram.nativeElement;
    expect(Array.from(root.querySelectorAll('[data-band]'), (b) => b.getAttribute('data-band')))
      .toEqual(['query:0', 'attention:0', 'block0.attn.concat:0']);
    const nodes = root.querySelectorAll('[data-node]');
    expect(Array.from(nodes).every((n) => n.querySelector('text')?.textContent?.trim())).toBeTrue();

    root.querySelector('[data-node="block0.ffn.act:0"]')!.dispatchEvent(new MouseEvent('click'));
    diagram.detectChanges();
    root.querySelector<HTMLButtonElement>('[data-testid="flow-detail"] button')!.click();
    expect(opened).toEqual(['ffn']);
  });

  it('hides what is off the path when pruning and keeps the path while inspecting it', () => {
    const net = small([1, -1]);
    const diagram = TestBed.createComponent(FlowDiagram);
    diagram.componentRef.setInput('net', net);
    diagram.componentRef.setInput('prune', true);
    diagram.detectChanges();
    const root: HTMLElement = diagram.nativeElement;
    document.body.appendChild(root);
    const node = (id: string) => root.querySelector<SVGElement>(`[data-node="${id}"]`)!;
    const send = (id: string, event: Event) => {
      node(id).dispatchEvent(event);
      diagram.detectChanges();
    };
    const gone = () => root.querySelectorAll('.gone').length;
    const path = pathToWinner(net, 'embedding_sum:0');

    expect(gone()).toBe(0);
    send('embedding_sum:0', new MouseEvent('click'));
    const hidden = gone();
    expect(node('block0.ln1:1').classList).toContain('gone');
    expect(node('block0.ln1:0').classList).not.toContain('gone');
    expect(root.querySelectorAll('line.on').length).toBe(path.lines.size);

    send('block0.ln1:0', new MouseEvent('click'));
    expect(gone()).toBe(hidden);
    expect(root.querySelectorAll('line.on.gone').length).toBe(0);

    node('embedding_sum:0').focus();
    send('embedding_sum:0', new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    expect(document.activeElement).toBe(node('embedding_sum:0'));

    diagram.componentRef.setInput('prune', false);
    diagram.detectChanges();
    expect(gone()).toBe(0);
    diagram.componentRef.setInput('prune', true);
    send('block0.ln1:0', new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(gone()).toBe(0);
    root.remove();
  });

  it('reports whether an Embeddings circle is selected', () => {
    const diagram = TestBed.createComponent(FlowDiagram);
    diagram.componentRef.setInput('net', small([1, -1]));
    const reported: boolean[] = [];
    diagram.componentInstance.rootSelected.subscribe((value) => reported.push(value));
    diagram.detectChanges();
    const click = (id: string) => {
      diagram.nativeElement.querySelector(`[data-node="${id}"]`).dispatchEvent(new MouseEvent('click'));
      diagram.detectChanges();
    };

    click('block0.ln1:0');
    click('embedding_sum:0');
    click('embedding_sum:0');
    expect(reported).toEqual([false, true, false]);
  });

  it('shows an empty state without a forward pass', () => {
    const fixture = TestBed.createComponent(FlowGraph);
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Enter some text');
    expect(fixture.nativeElement.querySelector('.steps')).toBeNull();
  });
});
