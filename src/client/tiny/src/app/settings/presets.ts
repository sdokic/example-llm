import { Capabilities } from '../api/models';
import { checkNumber, checkSeed } from './validation';

export interface Preset<S> {
  readonly id: string;
  readonly name: string;
  /** Says what the settings are. It makes no promise about the quality of the output. */
  readonly description: string;
  readonly settings: S;
}

export interface GenerationSettings {
  readonly temperature: number | null;
  readonly topK: number | null;
  readonly steps: number | null;
  readonly seed: number | null;
}

export interface TrainingSettings {
  readonly seed: number | null;
  readonly steps: number | null;
  readonly learningRate: number | null;
}

/** The settings that the server uses when a generation request leaves them out. */
export function generationDefaults(c: Capabilities): GenerationSettings {
  const g = c.generation;
  return { temperature: g.temperature.default, topK: g.topK.default, steps: g.steps.default, seed: g.defaultSeed };
}

export function trainingDefaults(c: Capabilities): TrainingSettings {
  const t = c.training;
  return { seed: t.defaultSeed, steps: t.steps.default, learningRate: t.learningRate.default };
}

export function generationValid(c: Capabilities, s: GenerationSettings): boolean {
  const g = c.generation;
  return (
    checkNumber(s.temperature, g.temperature, false) === null &&
    checkNumber(s.topK, g.topK, true) === null &&
    checkNumber(s.steps, g.steps, false) === null &&
    checkSeed(s.seed) === null
  );
}

export function trainingValid(c: Capabilities, s: TrainingSettings): boolean {
  const t = c.training;
  return (
    checkNumber(s.steps, t.steps, true) === null &&
    checkNumber(s.learningRate, t.learningRate, true) === null &&
    checkSeed(s.seed) === null
  );
}

/** Named generation presets. Any preset the model's limits do not allow is left out, never adjusted. */
export function generationPresets(c: Capabilities): Preset<GenerationSettings>[] {
  const base = generationDefaults(c);
  const all: Preset<GenerationSettings>[] = [
    {
      id: 'greedy',
      name: 'Greedy',
      description: 'Always takes the most likely character (temperature 0).',
      settings: { ...base, temperature: 0, topK: null },
    },
    {
      id: 'focused',
      name: 'Focused',
      description: 'Samples with temperature 0.7 from the 5 most likely characters.',
      settings: { ...base, temperature: 0.7, topK: Math.min(5, c.generation.topK.max) },
    },
    {
      id: 'broad',
      name: 'Broader',
      description: 'Samples at temperature 1 from every character.',
      settings: { ...base, temperature: 1, topK: null },
    },
  ];
  return all.filter((p) => generationValid(c, p.settings));
}

export function trainingPresets(c: Capabilities): Preset<TrainingSettings>[] {
  const base = trainingDefaults(c);
  const all: Preset<TrainingSettings>[] = [
    {
      id: 'quick',
      name: 'Quick trial',
      description: `A short run of ${Math.min(200, c.training.steps.max)} steps. Other settings as in the default run.`,
      settings: { ...base, steps: Math.min(200, c.training.steps.max) },
    },
    {
      id: 'default',
      name: 'Default run',
      description: `The server's default settings (${base.steps} steps).`,
      settings: base,
    },
  ];
  return all.filter((p) => trainingValid(c, p.settings));
}

/** The preset whose settings equal the current ones, or null (shown as Custom). */
export function matchingPreset<S extends object>(presets: readonly Preset<S>[], current: S): Preset<S> | null {
  const keys = Object.keys(current) as (keyof S)[];
  return presets.find((p) => keys.every((k) => p.settings[k] === current[k])) ?? null;
}
