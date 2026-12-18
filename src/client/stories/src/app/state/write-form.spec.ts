import { MODEL } from '../testing/fixtures';
import { defaultFields, mapServerErrors, toRequest, validateFields } from './write-form';

const limits = MODEL.capabilities.generation;

describe('write form', () => {
  it('starts from the API defaults', () => {
    expect(defaultFields(limits, 'Hi')).toEqual({
      prompt: 'Hi',
      temperature: '0.8',
      topK: '40',
      seed: '42',
      maxTokens: '200',
    });
  });

  it('accepts the defaults and builds a request that asks for 20 candidates per step', () => {
    const f = defaultFields(limits, 'Once');
    expect(validateFields(f, limits)).toEqual({});
    expect(toRequest(f)).toEqual({ prompt: 'Once', temperature: 0.8, topK: 40, seed: 42, maxTokens: 200, candidates: 20 });
  });

  it('reports every invalid field using the published bounds', () => {
    const f = { prompt: 'x'.repeat(2001), temperature: '0', topK: '4097', seed: '-1', maxTokens: '513' };
    const errors = validateFields(f, limits);
    expect(Object.keys(errors).sort()).toEqual(['maxTokens', 'prompt', 'seed', 'temperature', 'topK']);
    expect(errors.temperature).toContain('above 0');
    expect(errors.prompt).toContain('2,000');
    expect(errors.maxTokens).toContain('512');
  });

  it('rejects empty, non-numeric and fractional integer input; allows top-k 0 and the temperature maximum', () => {
    const base = defaultFields(limits);
    expect(validateFields({ ...base, seed: '' }, limits).seed).toContain('required');
    expect(validateFields({ ...base, topK: 'abc' }, limits).topK).toContain('number');
    expect(validateFields({ ...base, maxTokens: '1.5' }, limits).maxTokens).toContain('whole');
    expect(validateFields({ ...base, topK: '0', temperature: '2' }, limits)).toEqual({});
  });

  it('maps server field names in any casing back to fields', () => {
    const { fields, other } = mapServerErrors({ TopK: ['bad'], prompt: ['long'], '': ['general'] });
    expect(fields).toEqual({ topK: 'bad', prompt: 'long' });
    expect(other).toEqual(['general']);
  });
});
