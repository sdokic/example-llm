import { ChangeDetectionStrategy, Component, ElementRef, computed, inject, effect, input, linkedSignal, output } from '@angular/core';
import { FlowLine, FlowMode, FlowNet, FlowNode, neighbours, pathToWinner } from './flow-network';

/** Draws the columns of a FlowNet one after another, from the first to the most likely character. */
@Component({
  selector: 'app-flow-diagram',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host { display: block; }
    .scroll { overflow-x: auto; }
    svg { display: block; }
    text { fill: var(--bs-body-color); font-size: 11px; }
    .index { font-size: 9px; text-anchor: end; dominant-baseline: middle; paint-order: stroke; stroke: var(--bs-body-bg); stroke-width: 3px; }
    .head-name { font-size: 9px; text-anchor: middle; dominant-baseline: middle; }
    .band { fill: var(--bs-secondary-bg); stroke: var(--bs-border-color); }
    .title { font-size: 16px; font-weight: 700; text-anchor: middle; fill: var(--llm-highlight); }
    .label { dominant-baseline: middle; }
    line { stroke: var(--bs-primary); opacity: 0.3; }
    line.negative { stroke: var(--bs-danger); stroke-dasharray: 4 3; }
    line.step { stroke: var(--bs-secondary-color); opacity: 0.7; }
    line.compare { stroke: var(--bs-secondary-color); opacity: 0.15; }
    line.attention { opacity: 0.55; }
    line.lead { stroke-width: 2; opacity: 0.95; }
    .skip { fill: none; stroke: var(--bs-secondary-color); stroke-width: 1.5; stroke-dasharray: 6 4; }
    .back { fill: var(--bs-body-bg); }
    .fill { fill: var(--bs-primary); }
    .ring { fill: none; stroke: var(--bs-body-color); }
    .negative .fill { fill: var(--bs-danger); }
    .negative .ring { stroke-dasharray: 3 2; }
    .minus { stroke: var(--bs-body-color); stroke-width: 1.5; stroke-dasharray: none; opacity: 1; }
    .winner { fill: none; stroke: var(--bs-success); stroke-width: 3; }
    .fire { animation: fire 500ms backwards; }
    line.off { opacity: 0.03; }
    line.on { opacity: 0.9; }
    line.on.compare, line.on.step { opacity: 0.8; }
    .skip.off { opacity: 0.1; }
    .skip.on { stroke: var(--bs-body-color); }
    .dim { opacity: 0.2; }
    line.gone, .skip.gone, g.gone { visibility: hidden; }
    .node { cursor: pointer; }
    .node:focus-visible { outline: 2px solid var(--bs-primary); }
    td, th { font-variant-numeric: tabular-nums; }
    .chosen .ring { stroke-width: 3; stroke-dasharray: none; }
    @keyframes fire { from { opacity: 0; } 60% { filter: drop-shadow(0 0 4px var(--bs-primary)); } }
    @media (prefers-reduced-motion: reduce) { .fire { animation: none; } }
    @media (forced-colors: active) {
      line, line.negative, line.step, .skip, .ring, .minus, .winner { stroke: CanvasText; }
      .back { fill: Canvas; }
      .band { fill: none; stroke: CanvasText; }
      .index { stroke: Canvas; }
      .fill, .negative .fill { fill: CanvasText; }
    }
  `,
  host: { '(keydown.escape)': 'clear()' },
  template: `
    @let n = net();
    @let p = path();
    @let k = kept();
    <div class="scroll">
    <svg [attr.width]="n.width" [attr.height]="n.height" [attr.viewBox]="'0 0 ' + n.width + ' ' + n.height" role="group"
      [attr.aria-label]="'Network of all steps, ending at the most likely character ' + n.winner.label + '. The same values are in the steps above.'">
      @for (band of bands(); track band.id) {
        <rect class="band" [attr.data-band]="band.id" [attr.x]="band.x" [attr.y]="band.y" [attr.width]="band.width"
          [attr.height]="band.height" rx="4" />
        <text class="head-name" [attr.transform]="band.label">h{{ band.head }}</text>
      }
      @for (run of runs(); track run) {
        @for (column of n.columns; track column.id; let i = $index) {
          <g class="fire" [style.animation-delay.ms]="i * 200">
            @for (l of column.lines; track $index) {
              <line [attr.x1]="l.from.x" [attr.y1]="l.from.y" [attr.x2]="l.to.x" [attr.y2]="l.to.y"
                [style.stroke-width]="lead(l) && !p ? null : width(l)" [class]="l.kind" [class.negative]="negative(l)"
                [class.lead]="lead(l) && !p" [class.on]="p?.lines?.has(l)" [class.off]="p && !p.lines.has(l)" [class.gone]="k && !k.lines.has(l)" />
            }
            @for (skip of n.skips; track skip.column) {
              @if (skip.column === column.id) {
                <path class="skip" [class.gone]="k && !keptSkip(skip.column)" [class.off]="p && !skipPath(skip.column)" [class.on]="skipPath(skip.column)"
                  [attr.d]="skipPath(skip.column) ?? skip.path" />
              }
            }
          </g>
        }
      }
        @for (column of n.columns; track column.id; let i = $index) {
          <g class="fire" [attr.data-column]="column.id" [style.animation-delay.ms]="i * 200">
            <text class="title" [attr.x]="column.x" y="20">{{ column.title }}</text>
            @for (node of column.nodes; track node.id) {
              <g [attr.data-node]="node.id" [class.negative]="node.value < 0" [class.dim]="p && !p.nodes.has(node.id)" [class.gone]="k && !k.nodes.has(node.id)"
                class="node" [class.chosen]="selected() === node.id" role="button"
                [attr.tabindex]="current() === node.id ? 0 : -1" [attr.aria-pressed]="selected() === node.id"
                [attr.aria-label]="column.title + ' [ ' + node.label + ' ]: ' + node.value.toFixed(3)"
                (click)="choose(node.id)" (keydown.enter)="choose(node.id)"
                (keydown.space)="$event.preventDefault(); choose(node.id)"
                (keydown)="move($event, i, node)" (focus)="enter(node.id)" (blur)="preview.set(null)"
                (mouseenter)="preview.set(node.id)" (mouseleave)="preview.set(null)">
                <title>{{ column.title }} [ {{ node.label }} ]: {{ node.value.toFixed(3) }}</title>
                <circle class="back" [attr.cx]="node.x" [attr.cy]="node.y" r="7" />
                <circle class="fill" [attr.cx]="node.x" [attr.cy]="node.y" r="7" [attr.fill-opacity]="node.strength" />
                <circle class="ring" [attr.cx]="node.x" [attr.cy]="node.y" r="7" />
                @if (node.value < 0) {
                  <line class="minus" [attr.x1]="node.x - 3.5" [attr.x2]="node.x + 3.5" [attr.y1]="node.y" [attr.y2]="node.y" />
                }
                @if (column.id === 'attention' || column.id === 'logits' || column.id === 'probabilities') {
                  <text class="label" [attr.x]="node.x + 13" [attr.y]="node.y + 1">{{ node.label }}</text>
                } @else {
                  <text class="index" [attr.x]="node.x - 10" [attr.y]="node.y - 5">{{ node.label }}</text>
                }
                @if (node.id === n.winner.id) {
                  <circle class="winner" [attr.cx]="node.x" [attr.cy]="node.y" r="11" />
                }
              </g>
            }
          </g>
        }
    </svg>
    </div>
    @if (detail(); as d) {
      <div class="small mt-2" data-testid="flow-detail">
        <p class="mb-1" aria-live="polite"><strong>{{ d.name }}</strong> = {{ d.value }}</p>
        <button type="button" class="btn btn-link btn-sm p-0 mb-1" (click)="open.emit(d.stage)"
          [attr.aria-label]="'Open ' + d.name + ' in the pipeline'">Open in pipeline</button>
        @if (d.terms.length) {
          <div class="table-responsive" tabindex="0" role="region" aria-label="Largest incoming terms">
            <table class="table table-sm w-auto mb-0">
              <caption>Five largest incoming terms by {{ mode() === 'weights' ? 'weight' : 'contribution' }}</caption>
              <thead><tr><th>From</th><th>input</th><th>weight</th><th>contribution</th></tr></thead>
              <tbody>
                @for (term of d.terms; track term.from) {
                  <tr><th scope="row">{{ term.from }}</th><td>{{ term.input }}</td><td>{{ term.weight }}</td><td>{{ term.contribution }}</td></tr>
                }
              </tbody>
            </table>
          </div>
        }
      </div>
    }
  `,
})
export class FlowDiagram {
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  readonly net = input.required<FlowNet>();
  readonly mode = input<FlowMode>('weights');
  /** The chosen node; a new network clears it. */
  protected readonly selected = linkedSignal<FlowNet, string | null>({ source: this.net, computation: () => null });
  /** The hovered or focused node. */
  protected readonly preview = linkedSignal<FlowNet, string | null>({ source: this.net, computation: () => null });
  /** The node that holds the diagram's one tab stop. */
  protected readonly current = linkedSignal<FlowNet, string>({
    source: this.net,
    computation: (net) => net.columns[0].nodes[0].id,
  });
  /** Hide, rather than fade, what is off the selected Embeddings node's path. */
  readonly prune = input(false);
  /** The Embeddings node whose path is kept while other nodes on it are inspected. */
  private readonly root = linkedSignal<FlowNet, string | null>({ source: this.net, computation: () => null });
  private readonly hasRoot = computed(() => this.root() !== null);
  /** Whether an Embeddings node is selected, so the prune switch has an effect. */
  readonly rootSelected = output<boolean>();
  /** What stays on screen, or null when nothing is hidden. */
  protected readonly kept = computed(() => {
    const root = this.root();
    return this.prune() && root !== null ? pathToWinner(this.net(), root) : null;
  });
  /** A preview shows direct links; a selected Embeddings node shows its path to the winner. */
  protected readonly path = computed(() => {
    const shown = this.shown();
    const kept = this.kept();
    if (!kept) return shown;
    if (!shown) return null;
    return {
      lines: new Set([...shown.lines].filter((l) => kept.lines.has(l))),
      shortcuts: shown.shortcuts.filter((c) => kept.shortcuts.includes(c)),
      nodes: new Set([...shown.nodes].filter((id) => kept.nodes.has(id))),
    };
  });
  private readonly shown = computed(() => {
    const net = this.net();
    const selected = this.selected();
    const preview = this.preview();
    if (preview !== null && preview !== selected) return neighbours(net, preview);
    if (selected === null) return null;
    return net.columns[0].nodes.some((n) => n.id === selected) ? pathToWinner(net, selected) : neighbours(net, selected);
  });
  /** A new entry redraws the links, which fires them again from the first column. */
  protected readonly runs = computed(() => [{ selected: this.selected() }]);

  protected readonly detail = computed(() => {
    const id = this.selected();
    if (id === null) return null;
    const columns = this.net().columns;
    const name = (node: FlowNode) => `${columns.find((c) => c.nodes.includes(node))!.title} [ ${node.label} ]`;
    const column = columns.find((c) => c.nodes.some((n) => n.id === id));
    const node = column?.nodes.find((n) => n.id === id);
    if (!column || !node) return null;
    const key = this.mode() === 'weights' ? 'weight' : 'contribution';
    const terms = column.lines
      .flatMap((l) => (l.term && l.to.id === id ? [{ from: l.from, ...l.term }] : []))
      .sort((a, b) => Math.abs(b[key]) - Math.abs(a[key]))
      .slice(0, 5)
      .map((t) => ({
        from: name(t.from), input: t.input.toFixed(3), weight: t.weight.toFixed(3), contribution: t.contribution.toFixed(3),
      }));
    return { name: name(node), value: node.value.toFixed(3), stage: column.stage, terms };
  });

  /** The stage that shows the selected value. */
  readonly open = output<string>();

  constructor() {
    effect(() => this.rootSelected.emit(this.hasRoot()));
  }

  /** One box per head behind the columns that are split by head. */
  protected readonly bands = computed(() =>
    this.net().columns.flatMap((column) => {
      const size = column.heads ? column.nodes.length / column.heads : 0;
      return Array.from({ length: column.heads }, (_, head) => {
        const top = column.nodes[head * size].y - 10;
        const height = column.nodes[(head + 1) * size - 1].y + 10 - top;
        return {
          id: `${column.id}:${head}`, head, x: column.x - 34, y: top, height,
          width: column.id === 'attention' ? 96 : 48,
          label: `translate(${column.x - 27}, ${top + height / 2})`,
        };
      });
    }),
  );

  protected width(line: FlowLine): number {
    return this.mode() === 'contributions' && line.term ? line.term.width : line.width;
  }

  protected negative(line: FlowLine): boolean {
    return this.mode() === 'contributions' && line.term ? line.term.contribution < 0 : line.negative;
  }

  /** The lead emphasis has a fixed width, so it must not hide a contribution's width. */
  protected lead(line: FlowLine): boolean {
    return line.lead && !(this.mode() === 'contributions' && line.term);
  }

  /** The lit arc into a column, or null. Several lit values share one arc, so they do not overlap into a band. */
  protected skipPath(column: string): string | null {
    const lit = this.path()?.shortcuts.filter((c) => c.column === column) ?? [];
    if (lit.length === 0) return null;
    return lit.length === 1 ? lit[0].path : this.net().skips.find((s) => s.column === column)!.path;
  }

  /** The arc to keep for a column when pruning, or null. */
  protected keptSkip(column: string): boolean {
    return this.kept()?.shortcuts.some((c) => c.column === column) ?? false;
  }

  protected choose(id: string): void {
    const clearing = this.selected() === id;
    const embedding = this.net().columns[0].nodes.some((n) => n.id === id);
    // Inspecting a node on a pruned path keeps the path; clearing it returns to the Embeddings node.
    if (!embedding && this.kept()) {
      this.selected.set(clearing ? this.root() : id);
    } else {
      this.root.set(embedding && !clearing ? id : null);
      this.selected.set(clearing ? null : id);
    }
    this.preview.set(null);
    this.current.set(id);
  }

  protected enter(id: string): void {
    this.current.set(id);
    this.preview.set(id);
  }

  protected clear(): void {
    this.root.set(null);
    this.selected.set(null);
    this.preview.set(null);
  }

  /** Up and down stay in the column; left and right go to the nearest node of the next one. */
  protected move(event: KeyboardEvent, column: number, node: FlowNode): void {
    const columns = this.net().columns;
    const kept = this.kept();
    const visible = (c: number) => columns[c]?.nodes.filter((n) => !kept || kept.nodes.has(n.id));
    const row = visible(column).indexOf(node);
    const nearest = (nodes: readonly FlowNode[] | undefined) =>
      nodes?.length ? nodes.reduce((best, n) => (Math.abs(n.y - node.y) < Math.abs(best.y - node.y) ? n : best)) : undefined;
    let target: FlowNode | undefined;
    switch (event.key) {
      case 'ArrowUp': target = visible(column)[row - 1]; break;
      case 'ArrowDown': target = visible(column)[row + 1]; break;
      case 'ArrowLeft': target = nearest(visible(column - 1)); break;
      case 'ArrowRight': target = nearest(visible(column + 1)); break;
      default: return;
    }
    event.preventDefault();
    if (target) this.host.nativeElement.querySelector<SVGElement>(`[data-node="${target.id}"]`)?.focus();
  }
}
