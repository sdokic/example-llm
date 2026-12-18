// The client shows what the server computed. This fails if any app source runs model math.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

const banned = ['Math.exp', 'Math.log', 'Math.sqrt', 'Math.tanh', 'Math.random', 'softmax'];

function* sources(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) yield* sources(path);
    else if (/\.(ts|html)$/.test(name) && !name.endsWith('.spec.ts')) yield path;
  }
}

// The Tokens screen shows what the server tokenized. These are signs of a tokenizer written in the client:
// reading character codes, turning text into bytes, or looping over merges.
const tokenizerHints = [/charCodeAt/, /codePointAt/, /TextEncoder/, /(for|while)\s*\([^)]*merge/i, /merges\s*[[.]/i];

let bad = 0;
let count = 0;
for (const file of sources('src/app')) {
  count++;
  const text = readFileSync(file, 'utf8');
  if (file.replaceAll('\\', '/').includes('src/app/tokens/')) {
    for (const hint of tokenizerHints) {
      if (hint.test(text)) {
        console.error(`${file} looks like it tokenizes text (${hint})`);
        bad++;
      }
    }
  }
  for (const word of banned) {
    if (text.includes(word)) {
      console.error(`${file} contains "${word}"`);
      bad++;
    }
  }
}
if (bad) process.exit(1);
console.log(`No model math in ${count} source files.`);
