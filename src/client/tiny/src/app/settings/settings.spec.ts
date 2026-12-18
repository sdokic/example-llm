import { HttpErrorResponse } from '@angular/common/http';
import { ValidationError, problemErrors, validationErrors } from '../api/api.service';
import { hubMessage, hubValidation } from '../api/training.service';
import { CAPABILITIES } from '../testing/fixtures';
import {
  generationDefaults,
  generationPresets,
  matchingPreset,
  trainingDefaults,
  trainingPresets,
} from './presets';
import { checkNumber, checkSeed, splitServerErrors } from './validation';

describe('checkNumber', () => {
  const steps = CAPABILITIES.generation.steps;
  const temperature = CAPABILITIES.generation.temperature;
  const learningRate = CAPABILITIES.training.learningRate;

  it('treats blank as fine for an optional field and an error for a required one', () => {
    expect(checkNumber(null, steps, true)).toBeNull();
    expect(checkNumber(null, steps, false)).toContain('Enter');
  });

  it('keeps zero as a value instead of blank', () => {
    expect(checkNumber(0, temperature, false)).toBeNull();
    expect(checkNumber(0, steps, false)).toContain('from 1 to 64');
  });

  it('rejects fractions for integers and non-finite numbers', () => {
    expect(checkNumber(1.5, steps, false)).toContain('whole number');
    expect(checkNumber(NaN, temperature, false)).not.toBeNull();
    expect(checkNumber(Infinity, temperature, false)).not.toBeNull();
  });

  it('applies inclusive and exclusive bounds as the server does', () => {
    expect(checkNumber(2, temperature, false)).toBeNull();
    expect(checkNumber(2.01, temperature, false)).not.toBeNull();
    expect(checkNumber(0, learningRate, false)).not.toBeNull();
    expect(checkNumber(Number.MIN_VALUE, learningRate, false)).toBeNull();
    expect(checkNumber(1, learningRate, false)).toBeNull();
    expect(checkNumber(1.0001, learningRate, false)).not.toBeNull();
  });
});

describe('checkSeed', () => {
  it('accepts blank and any safe integer, and rejects the rest', () => {
    expect(checkSeed(null)).toBeNull();
    expect(checkSeed(0)).toBeNull();
    expect(checkSeed(-5)).toBeNull();
    expect(checkSeed(1.5)).not.toBeNull();
    expect(checkSeed(2 ** 53)).not.toBeNull();
  });
});

describe('presets', () => {
  it('has the exact settings of each generation preset, with seed and steps from the defaults', () => {
    const [greedy, focused, broad] = generationPresets(CAPABILITIES);
    expect(greedy.settings).toEqual({ temperature: 0, topK: null, steps: 16, seed: 0 });
    expect(focused.settings).toEqual({ temperature: 0.7, topK: 4, steps: 16, seed: 0 });
    expect(broad.settings).toEqual({ temperature: 1, topK: null, steps: 16, seed: 0 });
  });

  it('leaves out a preset the limits do not allow instead of changing it', () => {
    const tight = { ...CAPABILITIES, generation: { ...CAPABILITIES.generation, temperature: { ...CAPABILITIES.generation.temperature, min: 0.5 } } };
    expect(generationPresets(tight).map((p) => p.id)).toEqual(['focused', 'broad']);
  });

  it('has a quick trial and the default run for training', () => {
    const [quick, def] = trainingPresets(CAPABILITIES);
    expect(quick.settings).toEqual({ seed: 42, steps: 200, learningRate: 0.01 });
    expect(def.settings).toEqual(trainingDefaults(CAPABILITIES));
    expect(def.settings.steps).toBe(6000);
  });

  it('finds the matching preset and nothing for an edited value', () => {
    const presets = generationPresets(CAPABILITIES);
    const base = generationDefaults(CAPABILITIES);
    expect(matchingPreset(presets, { ...base, temperature: 0 })?.name).toBe('Greedy');
    expect(matchingPreset(presets, { ...base, temperature: 0.3 })).toBeNull();
  });
});

describe('error transport', () => {
  it('keeps every field and message of a ProblemDetails body', () => {
    const e = problemErrors({ title: 'Invalid request', errors: { steps: ['a', 'b'], 'modifications[1].head': ['c'] } });
    expect(e?.errors).toEqual({ steps: ['a', 'b'], 'modifications[1].head': ['c'] });
    expect(e?.message).toBe('a');
  });

  it('reads validation errors from a 400 only', () => {
    const body = { errors: { topK: ['bad'] } };
    expect(validationErrors(new HttpErrorResponse({ status: 400, error: body }))?.errors).toEqual({ topK: ['bad'] });
    expect(validationErrors(new HttpErrorResponse({ status: 500, error: body }))).toBeNull();
    expect(validationErrors(new Error('x'))).toBeNull();
  });

  it('parses the versioned hub envelope and keeps every field', () => {
    const envelope = JSON.stringify({ kind: 'validation', version: 1, title: 'Invalid training request', errors: { steps: ['s'], learningRate: ['l'] } });
    const wrapped = new Error(`An unexpected error occurred invoking 'Train' on the server. HubException: ${envelope}`);
    expect(hubValidation(wrapped)?.errors).toEqual({ steps: ['s'], learningRate: ['l'] });
    expect(hubMessage(wrapped)).toBe('s');
  });

  it('falls back to the plain message for other, legacy and malformed failures', () => {
    expect(hubValidation(new Error('A training run is already in progress.'))).toBeNull();
    expect(hubMessage(new Error('A training run is already in progress.'))).toBe('A training run is already in progress.');
    expect(hubValidation(new Error('{"kind":"validation","version":2,"errors":{"a":["b"]}}'))).toBeNull();
    expect(hubValidation(new Error('{not json'))).toBeNull();
    expect(hubMessage(new Error('{not json'))).toBe('{not json');
  });

  it('shows messages for unknown fields in a general list', () => {
    const e = new ValidationError('Invalid', { steps: ['s'], batchSize: ['b'] });
    expect(splitServerErrors(e, ['steps'])).toEqual({ fields: { steps: ['s'] }, general: ['batchSize: b'] });
  });
});
