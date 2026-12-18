/**
 * Pure display helpers for the generation timeline (case 018). The probabilities are the ones the server sampled
 * from (after temperature and top-k). Nothing here computes model math: it sorts, labels and adds for display.
 */
import { GenerateStep } from '../api/models';
import { GenerationSettings } from '../settings/presets';

export interface Candidate {
  readonly token: number;
  readonly probability: number;
}

export interface CandidateSummary {
  /** The most likely tokens, highest first. Ties go to the lower token index, as the server does. */
  readonly top: readonly Candidate[];
  /** The sum of the probabilities that are not listed in `top`. */
  readonly others: number;
  /** How many tokens that sum covers. */
  readonly otherCount: number;
  /** 0 when the chosen token was the most likely one. */
  readonly chosenRank: number;
}

/** Every token, most likely first. */
export function ranked(probabilities: readonly number[]): Candidate[] {
  return probabilities
    .map((probability, token) => ({ token, probability }))
    .sort((a, b) => b.probability - a.probability || a.token - b.token);
}

/** The top `topN` candidates, a total for the rest, and where the chosen token ranked. */
export function candidates(step: Pick<GenerateStep, 'token' | 'probabilities'>, topN = 5): CandidateSummary {
  const all = ranked(step.probabilities);
  const top = all.slice(0, topN);
  const rest = all.slice(topN);
  return {
    top,
    others: rest.reduce((sum, c) => sum + c.probability, 0),
    otherCount: rest.length,
    chosenRank: all.findIndex((c) => c.token === step.token),
  };
}

/** Temperature 0 (or less) and top-k 1 leave exactly one candidate, so the choice was forced. */
export function isForced(settings: Pick<GenerationSettings, 'temperature' | 'topK'>): boolean {
  return (settings.temperature ?? 1) <= 0 || settings.topK === 1;
}

/** Excluded by top-k: only when top-k is set below the vocabulary size and the sampler gave the token exactly 0. */
export function isExcluded(probability: number, topK: number | null, vocabularySize: number): boolean {
  return topK !== null && topK < vocabularySize && probability === 0;
}

/** A character that stays legible: space and period get a symbol and a word for assistive technology. */
export function charLabel(text: string): { readonly symbol: string; readonly name: string } {
  if (text === ' ') return { symbol: '␣', name: 'space' };
  if (text === '.') return { symbol: '.', name: 'period' };
  return { symbol: text, name: text };
}

/** Text for a chosen token that was not the most likely, or null when it was. */
export function chosenNote(
  step: Pick<GenerateStep, 'token' | 'probabilities'>,
  vocabulary: readonly string[],
): string | null {
  const summary = candidates(step, 1);
  if (summary.chosenRank <= 0) return null;
  const best = summary.top[0];
  const name = (t: number) => charLabel(vocabulary[t] ?? `#${t}`).name;
  return `chosen although “${name(best.token)}” was more likely`;
}

export function percent(p: number): string {
  if (p === 0) return '0%';
  const v = p * 100;
  return v < 0.1 ? '<0.1%' : `${v.toFixed(v < 10 ? 1 : 0)}%`;
}

/** The text the model read for step `index`: everything before the token it produced, from its `contextStart`. */
export function stepWindow(prompt: string, steps: readonly GenerateStep[], index: number): string {
  const step = steps[index];
  if (!step) return '';
  const before = prompt + steps.slice(0, index).map((s) => s.text).join('');
  return before.slice(Math.min(Math.max(step.contextStart, 0), before.length));
}

/** The text produced up to and including step `index`. */
export function producedThrough(steps: readonly GenerateStep[], index: number): string {
  return steps.slice(0, index + 1).map((s) => s.text).join('');
}

export interface Page {
  readonly from: number;
  readonly to: number;
}

/** The entries to render: all of them when few, otherwise `size` of them starting near `offset`. */
export function pageAround(count: number, size: number, offset: number): Page {
  if (count <= size) return { from: 0, to: count };
  const from = Math.min(Math.max(offset, 0), count - size);
  return { from, to: from + size };
}
