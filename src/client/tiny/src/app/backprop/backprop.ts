import { ChangeDetectionStrategy, Component, computed, effect, inject, signal, untracked } from '@angular/core';
import { NamedTensor } from '../api/models';
import { ParamCanvas } from '../param-map/param-canvas';
import { ParamTarget, ParamValues } from '../param-map/param-values';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { BackpropStore } from './backprop.store';
import { GradTable } from './grad-table';
import { signWord, signed, signedDecimal } from './format';

/** The Backprop tab: loss per position, gradients walked backwards from the loss, and a nudge check of one weight. */
@Component({
  selector: 'app-backprop',
  imports: [GradTable, ParamCanvas, ParamValues],
  templateUrl: './backprop.html',
  styleUrl: './backprop.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Backprop {
  protected readonly store = inject(BackpropStore);
  protected readonly model = inject(ModelStore);

  protected readonly label = tokenLabel;
  protected readonly signed = signed;
  protected readonly signedDecimal = signedDecimal;
  protected spaced(text: string): string {
    return [...text].map(tokenLabel).join('');
  }
  protected readonly signWord = signWord;

  /** The gradient tensor chosen in the stage, or the first one the stage has. */
  private readonly chosenTensor = signal<string | null>(null);

  protected readonly maxLength = computed(() => this.store.limits()?.maxTextLength ?? 17);
  protected readonly allowed = computed(() => (this.model.model()?.vocabulary ?? []).map(tokenLabel).join(' '));

  protected readonly stageTensors = computed(() => {
    const available = this.store.activationGradients();
    return this.store.stage().gradients.filter((name) => available.has(name));
  });

  protected readonly tensorName = computed(() => {
    const names = this.stageTensors();
    const chosen = this.chosenTensor();
    return chosen !== null && names.includes(chosen) ? chosen : (names[0] ?? null);
  });

  protected readonly gradient = computed<NamedTensor | null>(() => {
    const name = this.tensorName();
    return name ? (this.store.activationGradients().get(name) ?? null) : null;
  });

  /** Characters that were the input at each position. */
  protected readonly inputLabels = computed(() => {
    const r = this.store.result();
    return r ? r.forward.tokenTexts.map(tokenLabel) : [];
  });

  protected readonly vocabularyLabels = computed(() => (this.model.model()?.vocabulary ?? []).map(tokenLabel));

  /** The output stage, for the chosen position: the server's probabilities, target indicator and logit gradient. */
  protected readonly outputRows = computed(() => {
    const r = this.store.result();
    const stage = this.store.stage();
    const probs = this.store.forwardTrace().get('probabilities');
    const dLogits = this.store.activationGradients().get('logits');
    const p = r?.positions[this.store.position()];
    if (stage.id !== 'loss' || !r || !probs || !dLogits || !p) return [];
    const vocab = probs.shape[1];
    const row = p.position;
    return this.vocabularyLabels().map((token, j) => ({
      token,
      probability: probs.values[row * vocab + j],
      target: p.targetIndicator[j],
      gradient: dLogits.values[row * vocab + j],
    }));
  });

  protected readonly selectedLabel = computed(() => {
    const sel = this.store.selected();
    return sel ? `${sel.tensor}[ ${sel.index} ]` : null;
  });

  /** The nudge is for the current selection, step and text; a result that is not stays hidden (the store clears it). */
  protected readonly roundedAway = computed(() => {
    const n = this.store.nudge();
    return n !== null && n.actualDelta === 0;
  });
  protected readonly roundedDifferent = computed(() => {
    const n = this.store.nudge();
    return n !== null && n.actualDelta !== 0 && n.actualDelta !== n.step;
  });

  constructor() {
    effect(() => {
      // Start once the model (and with it the server's limits) is known.
      if (this.model.model()) untracked(() => this.store.ensureStarted());
    });
  }

  protected onText(event: Event): void {
    void this.store.setText((event.target as HTMLInputElement).value);
  }

  protected onStep(event: Event): void {
    const raw = (event.target as HTMLInputElement).value.trim();
    const value = raw === '' ? null : Number(raw);
    this.store.setStep(value === null || Number.isNaN(value) ? null : value);
  }

  protected chooseTensor(event: Event): void {
    this.chosenTensor.set((event.target as HTMLSelectElement).value);
  }

  protected chooseStage(index: number): void {
    this.store.selectStage(index);
    this.chosenTensor.set(null);
  }

  protected pick(target: ParamTarget): void {
    this.store.select(target);
  }

  protected stageParams(): ReadonlySet<string> {
    return new Set(this.store.stage().params);
  }

  protected onStageKey(event: KeyboardEvent, index: number): void {
    const last = this.store.stages().length - 1;
    let next: number;
    switch (event.key) {
      case 'ArrowDown':
      case 'ArrowRight':
        next = index === last ? 0 : index + 1;
        break;
      case 'ArrowUp':
      case 'ArrowLeft':
        next = index === 0 ? last : index - 1;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = last;
        break;
      default:
        return;
    }
    event.preventDefault();
    this.chooseStage(next);
    (document.getElementById('bp-stage-' + next) as HTMLElement | null)?.focus();
  }
}
