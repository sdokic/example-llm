import { NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from '../attention/score-explanation';

export interface FlowNode {
  readonly id: string;
  readonly label: string;
  readonly x: number;
  readonly y: number;
  readonly value: number;
  /** |value| relative to the largest in the same column, 0 to 1. */
  readonly strength: number;
}

export interface FlowLine {
  readonly from: FlowNode;
  readonly to: FlowNode;
  /** weight: a learned weight; step: value by value; attention: an attention weight; compare: query to character. */
  readonly kind: 'weight' | 'step' | 'attention' | 'compare';
  readonly negative: boolean;
  readonly width: number;
  /** On the way into the most likely character. */
  readonly lead: boolean;
  /** Only on learned weights. */
  readonly term?: FlowTerm;
}

/** What a learned weight carries for this character. For display only. */
export interface FlowTerm {
  readonly input: number;
  readonly weight: number;
  readonly contribution: number;
  /** Line width when drawn by contribution. */
  readonly width: number;
}

export type FlowMode = 'weights' | 'contributions';

export interface FlowColumn {
  readonly id: string;
  readonly title: string;
  /** The pipeline stage that shows these values. */
  readonly stage: string;
  /** Number of equal head groups the nodes are split into; 0 when not split by head. */
  readonly heads: number;
  readonly x: number;
  readonly nodes: readonly FlowNode[];
  readonly lines: readonly FlowLine[];
}

/** A residual shortcut for one value. */
export interface FlowShortcut {
  readonly from: FlowNode;
  readonly to: FlowNode;
  readonly column: string;
  readonly path: string;
}

export interface FlowPath {
  readonly lines: ReadonlySet<FlowLine>;
  readonly shortcuts: readonly FlowShortcut[];
  readonly nodes: ReadonlySet<string>;
}

export interface FlowNet {
  readonly width: number;
  readonly height: number;
  readonly columns: readonly FlowColumn[];
  /** Residual shortcuts, drawn over the columns they skip. */
  readonly skips: readonly { readonly column: string; readonly path: string }[];
  /** Every value the two residual shortcuts carry, in column order. */
  readonly shortcuts: readonly FlowShortcut[];
  readonly winner: FlowNode;
  /** Columns where the summed contributions (plus bias) differ from the trace. */
  readonly mismatched: readonly string[];
}

const STAGE_OF: Readonly<Record<string, string>> = {
  embedding_sum: 'embeddings', 'block0.ln1': 'ln1', query: 'attention', attention: 'attention',
  'block0.attn.concat': 'attention', 'block0.attn.out': 'attention', 'block0.resid1': 'resid1', 'block0.ln2': 'ln2',
  'block0.ffn.pre': 'ffn', 'block0.ffn.act': 'ffn', 'block0.ffn.out': 'ffn', 'block0.resid2': 'resid2',
  ln_f: 'ln3', logits: 'logits', probabilities: 'probabilities',
};
const SPLIT_BY_HEAD = ['query', 'attention', 'block0.attn.concat'];

const GAP = 150;
const ROW = 22;
const TOP = 64;
const LEFT = 60;

/**
 * Places one position of the forward trace as columns of nodes. Layout only: values and weights are passed
 * through. Null when the trace or the weights are incomplete.
 */
export function flowNetwork(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  position: number,
  heads: number,
  tokenLabels: readonly string[],
  vocabulary: readonly string[],
): FlowNet | null {
  const row = (name: string): number[] | null => {
    const t = trace.find((x) => x.name === name);
    if (!t) return null;
    const size = t.shape[t.shape.length - 1];
    const values = t.values.slice(position * size, (position + 1) * size);
    return values.length === size ? values : null;
  };
  const names = [
    'embedding_sum', 'block0.ln1', 'block0.attn.concat', 'block0.attn.out', 'block0.resid1', 'block0.ln2',
    'block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out', 'block0.resid2', 'ln_f', 'logits', 'probabilities',
  ];
  const values = new Map(names.map((name) => [name, row(name)]));
  const queries = Array.from({ length: heads }, (_, h) => row(`block0.attn.head${h}.q`));
  const attention = Array.from({ length: heads }, (_, h) => row(`block0.attn.head${h}.weights`));
  const matrix = (name: string) => weights.find((t) => t.name === name)?.values;
  const wq = matrix('block0.attn.wq');
  const wo = matrix('block0.attn.wo');
  const w1 = matrix('block0.ffn.w1');
  const w2 = matrix('block0.ffn.w2');
  const embedding = matrix('tok_emb');
  const b1 = matrix('block0.ffn.b1');
  const b2 = matrix('block0.ffn.b2');
  if ([...values.values(), ...queries, ...attention].some((v) => !v) || !wq || !wo || !w1 || !w2 || !embedding || !b1 || !b2) return null;

  const get = (name: string) => values.get(name)!;
  const characters = position + 1;
  const tallest = Math.max(vocabulary.length, get('block0.ffn.pre').length, heads * characters);
  const height = TOP + ROW * tallest;

  const columns: FlowColumn[] = [];
  const add = (id: string, title: string, data: readonly number[], labels?: readonly string[]): FlowColumn & { lines: FlowLine[] } => {
    const x = LEFT + GAP * columns.length;
    const largest = Math.max(...data.map(Math.abs)) || 1;
    const start = TOP + (ROW * (tallest - data.length)) / 2;
    const nodes = data.map((value, i) => ({
      id: `${id}:${i}`, label: labels?.[i] ?? String(i), x, y: start + ROW * (i + 0.5), value,
      strength: Math.abs(value) / largest,
    }));
    const column = {
      id, title, stage: STAGE_OF[id], heads: SPLIT_BY_HEAD.includes(id) ? heads : 0, x, nodes, lines: [] as FlowLine[],
    };
    columns.push(column);
    return column;
  };
  const line = (from: FlowNode, to: FlowNode, kind: FlowLine['kind'], negative = false, width = 1, lead = false): FlowLine =>
    ({ from, to, kind, negative, width, lead });
  const mismatched: string[] = [];
  const scaled = (value: number, largest: number) => 0.2 + 2.3 * (Math.abs(value) / largest);
  const largestOf = (rows: readonly (readonly number[])[]) => Math.max(...rows.flat().map(Math.abs)) || 1;
  /** One line per weight of a [from x to] row-major matrix. */
  const dense = (
    from: FlowColumn, to: FlowColumn, w: (i: number, j: number) => number, bias?: readonly number[], leadTo = -1,
  ): FlowLine[] => {
    const all = from.nodes.map((_, i) => to.nodes.map((_, j) => w(i, j)));
    const products = all.map((row, i) => row.map((weight) => from.nodes[i].value * weight));
    const largest = largestOf(all);
    const largestProduct = largestOf(products);
    const differs = to.nodes.some((node, j) => {
      const sum = products.reduce((a, row) => a + row[j], bias?.[j] ?? 0);
      return !(Math.abs(sum - node.value) <= CHECK_TOLERANCE);
    });
    if (differs) mismatched.push(to.title);
    return from.nodes.flatMap((f, i) =>
      to.nodes.map((t, j) => ({
        ...line(f, t, 'weight', all[i][j] < 0, scaled(all[i][j], largest), j === leadTo),
        term: {
          input: f.value, weight: all[i][j], contribution: products[i][j],
          width: scaled(products[i][j], largestProduct),
        },
      })),
    );
  };
  const straight = (from: FlowColumn, to: FlowColumn, leadTo = -1): FlowLine[] =>
    to.nodes.map((t, i) => line(from.nodes[i], t, 'step', false, 1, i === leadTo));

  const probabilities = get('probabilities');
  const best = probabilities.reduce((b, p, i) => (p > probabilities[b] ? i : b), 0);

  const sum = add('embedding_sum', 'Embeddings', get('embedding_sum'));
  const ln1 = add('block0.ln1', 'LayerNorm 1', get('block0.ln1'));
  ln1.lines.push(...straight(sum, ln1));

  const q = add('query', 'Query', queries.flatMap((v) => v!));
  q.lines.push(...dense(ln1, q, (i, j) => wq[i * q.nodes.length + j]));

  const headSize = queries[0]!.length;
  const labels = Array.from({ length: heads }, (_, h) =>
    tokenLabels.slice(0, characters).map((t, i) => `h${h} ${t}${i}`)).flat();
  const att = add('attention', 'Attention', attention.flatMap((v) => v!.slice(0, characters)), labels);
  att.nodes.forEach((node, i) => {
    const head = Math.floor(i / characters);
    q.nodes.slice(head * headSize, (head + 1) * headSize).forEach((from) => att.lines.push(line(from, node, 'compare')));
  });

  const concat = add('block0.attn.concat', 'Head outputs', get('block0.attn.concat'));
  att.nodes.forEach((from, i) => {
    const head = Math.floor(i / characters);
    concat.nodes.slice(head * headSize, (head + 1) * headSize).forEach((to) =>
      concat.lines.push(line(from, to, 'attention', false, 0.2 + 3.8 * from.value)));
  });

  const attnOut = add('block0.attn.out', 'Attention out', get('block0.attn.out'));
  attnOut.lines.push(...dense(concat, attnOut, (i, j) => wo[i * attnOut.nodes.length + j]));
  const resid1 = add('block0.resid1', 'Residual 1', get('block0.resid1'));
  resid1.lines.push(...straight(attnOut, resid1));
  const ln2 = add('block0.ln2', 'LayerNorm 2', get('block0.ln2'));
  ln2.lines.push(...straight(resid1, ln2));
  const pre = add('block0.ffn.pre', 'Expand', get('block0.ffn.pre'));
  pre.lines.push(...dense(ln2, pre, (i, j) => w1[i * pre.nodes.length + j], b1));
  const act = add('block0.ffn.act', 'GELU', get('block0.ffn.act'));
  act.lines.push(...straight(pre, act));
  const out = add('block0.ffn.out', 'Project', get('block0.ffn.out'));
  out.lines.push(...dense(act, out, (i, j) => w2[i * out.nodes.length + j], b2));
  const resid2 = add('block0.resid2', 'Residual 2', get('block0.resid2'));
  resid2.lines.push(...straight(out, resid2));
  const lnF = add('ln_f', 'LayerNorm 3', get('ln_f'));
  lnF.lines.push(...straight(resid2, lnF));
  const logits = add('logits', 'Logits', get('logits'), vocabulary);
  // tok_emb is [vocabulary x dModel], so the weight from value i to character j is at [ j ][ i ].
  logits.lines.push(...dense(lnF, logits, (i, j) => embedding[j * lnF.nodes.length + i], undefined, best));
  const probs = add('probabilities', 'Probabilities', probabilities, vocabulary);
  probs.lines.push(...straight(logits, probs, best));

  const pairs = [[sum, resid1], [resid1, resid2]];
  const arc = (a: FlowNode, b: FlowNode, y: number) =>
    `M ${a.x} ${a.y} C ${a.x + 40} ${y}, ${a.x + 60} ${y}, ${a.x + 100} ${y} H ${b.x - 100} C ${b.x - 60} ${y}, ${b.x - 40} ${y}, ${b.x} ${b.y}`;
  const shortcuts = pairs.flatMap(([from, to], i) =>
    from.nodes.map((node, d) => ({ from: node, to: to.nodes[d], column: to.id, path: arc(node, to.nodes[d], 34 + i * 12) })));
  // Without a selection one arc stands for each whole shortcut.
  const skips = pairs.map(([, to]) => shortcuts.find((c) => c.column === to.id)!);

  return { width: LEFT + GAP * (columns.length - 1) + 90, height, columns, skips, shortcuts, winner: probs.nodes[best], mismatched };
}

/** The drawn links directly into and out of one node. */
export function neighbours(net: FlowNet, id: string): FlowPath {
  const touches = (edge: { from: FlowNode; to: FlowNode }) => edge.from.id === id || edge.to.id === id;
  const lines = net.columns.flatMap((c) => c.lines).filter(touches);
  const shortcuts = net.shortcuts.filter(touches);
  return {
    lines: new Set(lines),
    shortcuts,
    nodes: new Set([id, ...[...lines, ...shortcuts].flatMap((e) => [e.from.id, e.to.id])]),
  };
}

/**
 * The drawn links that start at one node and end at the most likely character: those reachable forwards from
 * the node that can also be followed back from the winner. It follows the wiring only and computes no values.
 */
export function pathToWinner(net: FlowNet, start: string): FlowPath {
  const edges = net.columns.map((column) => [
    ...column.lines,
    ...net.shortcuts.filter((c) => c.column === column.id),
  ]);
  const reached = new Set([start]);
  for (const column of edges) {
    for (const edge of column) if (reached.has(edge.from.id)) reached.add(edge.to.id);
  }
  const leads = new Set([net.winner.id]);
  for (const column of [...edges].reverse()) {
    for (const edge of column) if (leads.has(edge.to.id)) leads.add(edge.from.id);
  }
  const used = (edge: { from: FlowNode; to: FlowNode }) => reached.has(edge.from.id) && leads.has(edge.to.id);
  return {
    lines: new Set(net.columns.flatMap((c) => c.lines).filter(used)),
    shortcuts: net.shortcuts.filter(used),
    nodes: new Set([...reached].filter((id) => leads.has(id))),
  };
}
