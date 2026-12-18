import { NdjsonSplitter, readNdjson } from './ndjson';

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const chunk of chunks) c.enqueue(enc.encode(chunk));
      c.close();
    },
  });
}

describe('NdjsonSplitter', () => {
  it('returns only complete lines and keeps the rest', () => {
    const s = new NdjsonSplitter();
    expect(s.push('{"a":1}\n{"a"')).toEqual(['{"a":1}']);
    expect(s.push(':2}\n')).toEqual(['{"a":2}']);
  });

  it('flushes a last line without a newline', () => {
    const s = new NdjsonSplitter();
    expect(s.push('{"a":1}')).toEqual([]);
    expect(s.flush()).toEqual(['{"a":1}']);
  });
});

describe('readNdjson', () => {
  it('parses lines that are cut in the middle by chunk boundaries', async () => {
    const out: unknown[] = [];
    for await (const o of readNdjson(streamOf(['{"n":1}\n{"n"', ':2}\n{"n":3}\n']))) out.push(o);
    expect(out).toEqual([{ n: 1 }, { n: 2 }, { n: 3 }]);
  });

  it('yields each object before the stream ends', async () => {
    let close!: () => void;
    const enc = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(enc.encode('{"n":1}\n'));
        close = () => c.close();
      },
    });
    const it = readNdjson<{ n: number }>(body);
    const first = await it.next();
    expect(first.value).toEqual({ n: 1 }); // arrived while the stream is still open
    close();
    expect((await it.next()).done).toBeTrue();
  });
});
