import { NdjsonSplitter, readNdjson } from './ndjson';

function bodyOf(...chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const chunk of chunks) c.enqueue(enc.encode(chunk));
      c.close();
    },
  });
}

async function collect(body: ReadableStream<Uint8Array>): Promise<unknown[]> {
  const out: unknown[] = [];
  for await (const v of readNdjson(body)) out.push(v);
  return out;
}

describe('NdjsonSplitter', () => {
  it('holds a partial line until its end arrives', () => {
    const s = new NdjsonSplitter();
    expect(s.push('{"a":1}\n{"b"')).toEqual(['{"a":1}']);
    expect(s.push(':2}\n')).toEqual(['{"b":2}']);
  });

  it('skips blank lines and flushes a last line without newline', () => {
    const s = new NdjsonSplitter();
    expect(s.push('\n\n{"a":1}\n\n{"z":0}')).toEqual(['{"a":1}']);
    expect(s.flush()).toEqual(['{"z":0}']);
  });
});

describe('readNdjson', () => {
  it('parses records split across chunks', async () => {
    expect(await collect(bodyOf('{"a":1}\n{"b"', ':2}\n'))).toEqual([{ a: 1 }, { b: 2 }]);
  });

  it('keeps a multi-byte character that is split between chunks', async () => {
    const bytes = new TextEncoder().encode('{"t":"é"}\n');
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, 7)); // cuts é in half
        c.enqueue(bytes.slice(7));
        c.close();
      },
    });
    expect(await collect(body)).toEqual([{ t: 'é' }]);
  });

  it('rejects invalid JSON', async () => {
    await expectAsync(collect(bodyOf('{"a":1}\nnot json\n'))).toBeRejected();
  });
});
