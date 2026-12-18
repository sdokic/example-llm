# data

Two files, both produced by a documented command from the repository root.

| File | Made by | What |
|---|---|---|
| `corpus.txt` | `make-corpus` | Toy-grammar training text, one sentence per line |
| `weights.json` | `train` | The 1,004 trained parameters |

**The model is trained on a toy grammar, so its output is only plausible in that narrow domain.** Anything that is not a sentence like the ones below gives noise.

## corpus.txt

All 240 distinct sentences of a small grammar, written one per line in a seeded random order. Newlines are file formatting only (the vocabulary has no newline). The trainer joins the lines with one space.

```
sentence := determiner noun verb [place] "."
determiner := the | a
noun       := cat | dog | fox | hen | owl | pig
verb       := ran | sat | hid | ate | dug
place      := here | home | away
```

Examples: `the cat ran.`, `a fox hid away.` There are 2 x 6 x 5 x (1 + 3) = 240 sentences, each at most 17 characters, so a training window of 17 characters can hold one whole sentence. Which noun, verb and ending follow is random, so even a perfect model cannot get the loss to 0.

Regenerate (the same seed gives the same file):

```
dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt
```

**Split.** The last 10% of the lines (24 sentences) are validation, the other 216 are training. The validation sentences are never trained on, so the validation loss measures sentences the model has not seen.

## weights.json

Format: an object keyed by tensor name, each value `{ "shape": [...], "data": [...] }` with row-major data. Names and shapes are the ones in `Llm.Core` (`ParameterSpec`), so the API and UI use the file without changes.

Reproduce (about 15 seconds):

```
dotnet run --project src/llm/tiny/Llm.Trainer -- train --seed 42 --steps 6000 --lr 0.01 --batch 16 --clip 1 --any-start 0.8 --corpus data/corpus.txt --out data/weights.json
```

These are also the defaults, so `train --seed 42` is the same command.

| Setting | Value |
|---|---|
| Parameters | 1,004 (counted by the trainer from the config) |
| Initialization | seeded random, seed 42 (`ModelWeights.CreateRandom`) |
| Optimizer | Adam, learning rate 0.01, betas 0.9 and 0.999, epsilon 1e-8 |
| Gradient clipping | global norm 1 |
| Steps and batch | 6000 steps of 16 windows of 17 characters |
| Window start | 80% at any position, 20% at a sentence start (`--any-start 0.8`) |

Why `--any-start`: generation slides a 16-character context, so after the first sentence the model sees text that does not begin at a sentence start. Training only on sentence-start windows gave a good first sentence and then noise. With 80% any-start windows, 35 of the 37 sentences generated after the first one are in the grammar (see "How the settings were chosen" in `.github/notes/note-007.md`).

Result of the committed run:

| | Loss (nats per character) |
|---|---|
| Uniform guess (`ln 28`) | 3.332 |
| Training sentences | 0.3956 |
| Validation sentences | 0.4373 |

The losses are measured on windows that start at a sentence start, as the UI prompt does.

Sample, from the `train` output (prompt `the `, temperature 0.7, top-k 5, seed 42):

```
the owl ate home. the cat ran home. the cat
```

Grammar check from the same run: 35 of 37 sentences generated after the first one (600 characters, same sampling) are sentences of the grammar. `Llm.Tests` repeats this check on the committed file and fails if the corpus is not what `make-corpus` writes or the weights are not a trained model.

**Reproducibility.** The same command gives the same file on the same platform: it was made on Windows with .NET SDK 10.0.401, and a second run, and a Debug and a Release build, gave identical bytes. `MathF.Exp` and `MathF.Tanh` can differ in the last bit between operating systems or CPUs, so another platform should reach the same losses to about three digits but may write different bytes.

The Training section of the app, run with its default settings (seed 42, 6000 steps, learning rate 0.01) against the API built in Release mode, reproduces this run: it took about 21 s here and ended with training loss 0.3956 and validation loss 0.4373. A Debug build of the API is about ten times slower.

## Untrained weights

`init-weights` writes seeded random weights without training. They are for tests and demos, and text generated with them is gibberish. If you overwrite `weights.json` with them, the notes in the app that say the model is trained are wrong until you restore the trained file:

```
dotnet run --project src/llm/tiny/Llm.Trainer -- init-weights --seed 42 --out data/weights.json
```
