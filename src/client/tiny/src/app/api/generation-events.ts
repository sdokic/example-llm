import { GenerateEvent } from './models';

/** A generation stream that broke the protocol: bad record, wrong order, wrong counts, or a connection that ended early. */
export class GenerationStreamError extends Error {}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const isCount = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0;

/** Checks the shape of one record. Only the fields the client uses are required. */
export function parseGenerateEvent(raw: unknown): GenerateEvent {
  if (!isObject(raw)) throw new GenerationStreamError('The server sent a record that is not an object.');
  switch (raw['type']) {
    case 'started':
      if (raw['streamVersion'] === 2 && isCount(raw['totalSteps']) && isCount(raw['contextLength'])) {
        return raw as unknown as GenerateEvent;
      }
      throw new GenerationStreamError('The server sent an invalid start record.');
    case 'step':
      if (
        isCount(raw['step']) &&
        isCount(raw['token']) &&
        typeof raw['text'] === 'string' &&
        Array.isArray(raw['probabilities']) &&
        isCount(raw['contextStart'])
      ) {
        return raw as unknown as GenerateEvent;
      }
      throw new GenerationStreamError('The server sent an invalid step record.');
    case 'completed':
      if (isCount(raw['generatedSteps']) && raw['finishReason'] === 'steps') return raw as unknown as GenerateEvent;
      throw new GenerationStreamError('The server sent an invalid completion record.');
    case 'error':
      if (typeof raw['code'] === 'string' && typeof raw['message'] === 'string') return raw as unknown as GenerateEvent;
      throw new GenerationStreamError('The server sent an invalid error record.');
    case undefined:
      if (isCount(raw['step']) && 'probabilities' in raw) {
        throw new GenerationStreamError(
          'The server answered with the older step-only stream, which cannot confirm that generation finished. Update the API.',
        );
      }
      throw new GenerationStreamError('The server sent a record without a type.');
    default:
      throw new GenerationStreamError('The server sent a record of an unknown type.');
  }
}

/**
 * Validates a stream of decoded records and yields typed events. Order is: started, steps with contiguous
 * indices, then exactly one completed or error record. The generator returns right after the terminal record.
 * It throws if a record is malformed or out of order, if a completion count disagrees with the steps received,
 * or if the records end before a terminal one (early end of the connection). Events yielded before the throw stay valid.
 */
export async function* checkedGenerateEvents(
  records: AsyncIterable<unknown>,
  expectedSteps?: number,
): AsyncGenerator<GenerateEvent> {
  let total: number | null = null;
  let received = 0;
  for await (const raw of records) {
    const event = parseGenerateEvent(raw);
    if (event.type === 'started') {
      if (total !== null) throw new GenerationStreamError('The server sent a second start record.');
      if (expectedSteps !== undefined && event.totalSteps !== expectedSteps) {
        throw new GenerationStreamError(
          `The server will generate ${event.totalSteps} steps, but ${expectedSteps} were requested.`,
        );
      }
      total = event.totalSteps;
      yield event;
      continue;
    }
    if (total === null) throw new GenerationStreamError('The server sent a record before the start record.');
    if (event.type === 'step') {
      if (event.step !== received) {
        throw new GenerationStreamError(`Expected step ${received} but the server sent step ${event.step}.`);
      }
      if (received >= total) throw new GenerationStreamError('The server sent more steps than it announced.');
      received++;
      yield event;
      continue;
    }
    if (event.type === 'completed' && (event.generatedSteps !== received || received !== total)) {
      throw new GenerationStreamError(
        `The server reported completion after ${event.generatedSteps} steps, but ${received} of ${total} arrived.`,
      );
    }
    yield event;
    return;
  }
  throw new GenerationStreamError(
    `The connection closed before the server finished (${received} of ${total ?? 'an unknown number of'} steps arrived).`,
  );
}
