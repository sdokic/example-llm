// The client shows what the server computed. This fails if the training section runs model math.
import { readFileSync } from 'node:fs';

const files = [
  'src/app/training/training.store.ts',
  'src/app/training/training.ts',
  'src/app/training/training.html',
  'src/app/training/training-summary.ts',
  'src/app/training/training-summary.html',
  'src/app/training/loss-chart.ts',
  'src/app/training/loss-math.ts',
  'src/app/training/sample-list.ts',
  'src/app/api/training.service.ts',
];
const banned = ['Math.exp', 'Math.log', 'Math.sqrt', 'Math.tanh', 'Math.random', 'softmax'];

let bad = 0;
for (const file of files) {
  const text = readFileSync(file, 'utf8');
  for (const word of banned) {
    if (text.includes(word)) {
      console.error(`${file} contains "${word}"`);
      bad++;
    }
  }
}
if (bad) process.exit(1);
console.log(`No model math in ${files.length} training files.`);
