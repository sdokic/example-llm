import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';
import { Network, NetworkNode } from './ffn-network';

export interface NodeChoice {
   readonly layer: 'hidden' | 'out';
   readonly index: number;
}

/**
 * The feed-forward layer as a network. Clicking is a pointer shortcut; the card's value buttons are the
 * keyboard path to the same selection.
 */
@Component({
   selector: 'app-ffn-diagram',
   changeDetection: ChangeDetectionStrategy.OnPush,
   styles: `
    svg { display: block; max-width: 460px; width: 100%; height: auto; margin: 0 auto; }
    .heads { max-width: 460px; margin: 0 auto; }
    line { stroke: var(--bs-primary); opacity: 0.35; }
    line.negative { stroke: var(--bs-danger); stroke-dasharray: 4 3; }
    line.faded { opacity: 0.04; }
    line.strong { opacity: 1; }
    .back { fill: var(--bs-body-bg); stroke: none; }
    .fill { fill: var(--bs-primary); }
    .negative .fill { fill: var(--bs-danger); }
    .ring { fill: none; stroke: var(--bs-body-color); stroke-width: 1; }
    .negative .ring { stroke-dasharray: 3 2; }
    .chosen .ring { stroke-width: 3; stroke-dasharray: none; }
    .selectable { cursor: pointer; }
    line.minus, .negative line.minus { stroke: var(--bs-body-color); stroke-width: 1.5; stroke-dasharray: none; opacity: 1; }
    @media (forced-colors: active) {
      line, line.negative, .ring, .minus { stroke: CanvasText; }
      .back { fill: Canvas; }
      .fill, .negative .fill { fill: CanvasText; }
      line.minus, .negative line.minus { stroke: Highlight; }
    }
  `,
   template: `
    @let n = network();
    <div class="heads d-flex justify-content-between h6 fw-bold text-accent">
      <span class="font-monospace">block0.ln2</span>
      <span class="text-body">{{ count('hidden') }} neurons</span><span class="font-monospace">block0.ffn.out</span>
    </div>
    <svg [attr.viewBox]="'0 0 ' + n.width + ' ' + n.height" role="img" [attr.aria-label]="description()">
      @for (l of n.lines; track $index) {
        <line [attr.x1]="l.from.x" [attr.y1]="l.from.y" [attr.x2]="l.to.x" [attr.y2]="l.to.y"
          [attr.stroke-width]="l.width" [class.negative]="l.weight < 0"
          [class.strong]="selected() !== null && isChosen(l.to)"
          [class.faded]="selected() !== null && !isChosen(l.to)" />
      }
      @for (node of n.nodes; track $index) {
        <g [attr.data-node]="node.column + '-' + node.index" [class.negative]="node.value < 0"
          [class.chosen]="isChosen(node)" [class.selectable]="node.column !== 'in'" (click)="choose(node)">
          <title>{{ name(node) }}: {{ node.value.toFixed(3) }}</title>
          <circle class="back" [attr.cx]="node.x" [attr.cy]="node.y" [attr.r]="n.radius" />
          <circle class="fill" [attr.cx]="node.x" [attr.cy]="node.y" [attr.r]="n.radius"
            [attr.fill-opacity]="node.strength" />
          <circle class="ring" [attr.cx]="node.x" [attr.cy]="node.y" [attr.r]="n.radius" />
          @if (node.value < 0) {
            <line class="minus"
              [attr.x1]="node.x - 3.5" [attr.x2]="node.x + 3.5" [attr.y1]="node.y" [attr.y2]="node.y" />
          }
        </g>
      }
    </svg>
    <p class="small text-body-secondary mb-2">
      Each line is one learned weight: thicker is larger, solid is positive, dashed is negative. Circles show the
      values at this position: stronger fill is larger within its column, and a minus sign with a dashed edge is
      negative. Biases are not drawn. Select a neuron or output to see only the lines that feed it; select it again
      or press Escape to see all.
    </p>
  `,
})
export class FfnDiagram {
   readonly network = input.required<Network>();
   readonly selected = input<NodeChoice | null>(null);
   readonly picked = output<NodeChoice>();

   protected readonly description = computed(() => {
      const s = this.selected();
      const shown = s
         ? `Highlighted: the lines into ${s.layer === 'hidden' ? 'hidden neuron n' : 'output d'}${s.index}.`
         : 'All lines are shown.';
      return `Feed-forward network: block0.ln2 with ${this.count('in')} values, ${this.count('hidden')} hidden neurons, block0.ffn.out with ${this.count('out')} values, ${this.network().lines.length} weights. ${shown} The values are in the buttons below.`;
   });

   protected count(column: NetworkNode['column']): number {
      return this.network().nodes.filter((n) => n.column === column).length;
   }

   protected name(node: NetworkNode): string {
      return `${{ in: 'Input ', hidden: 'Hidden neuron n', out: 'Output d' }[node.column]}${node.index}`;
   }

   protected isChosen(node: NetworkNode): boolean {
      const s = this.selected();
      return s !== null && s.layer === node.column && s.index === node.index;
   }

   protected choose(node: NetworkNode): void {
      if (node.column !== 'in') this.picked.emit({ layer: node.column, index: node.index });
   }
}
