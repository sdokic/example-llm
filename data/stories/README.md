# data/stories

The stories model (cases 022 to 025) is a separate, larger model trained on TinyStories. It does not touch the 1,004-parameter model or `data/weights.json`. This file starts with the data part (case 023); cases 024 and 025 add the model and the training results.

## Source data

- **Dataset:** TinyStories (Eldan and Li, 2023), the files `TinyStories-train.txt` and `TinyStories-valid.txt` placed in the repository root. Both are ignored by git; never commit them.
- **License:** `cdla-sharing-1.0` (Community Data License Agreement, Sharing, version 1.0).
- **Revision:** not recorded when the files were downloaded, so they are identified by size and SHA-256:

| File | Bytes | SHA-256 |
|---|---|---|
| `TinyStories-train.txt` | 1,924,281,556 | `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f` |
| `TinyStories-valid.txt` | 19,447,282 | `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4` |

A story ends with a line that equals `<|endoftext|>`.

## Commands, in order

Run from the repository root. Add `-c Release` for speed; none of them needs it (each takes seconds).

```
dotnet run --project src/llm/stories/Llm.Stories.Trainer -- make-slices
dotnet run --project src/llm/stories/Llm.Stories.Trainer -- train-tokenizer
dotnet run --project src/llm/stories/Llm.Stories.Trainer -- encode --input data/tinystories/train-20mb.txt --out data/stories/train.tokens.bin
dotnet run --project src/llm/stories/Llm.Stories.Trainer -- encode --input data/tinystories/valid-2mb.txt --out data/stories/valid.tokens.bin
```

| Command | Reads | Writes | Defaults |
|---|---|---|---|
| `make-slices` | the two source files, one story at a time | `data/tinystories/train-20mb.txt`, `valid-2mb.txt` | `--train-source TinyStories-train.txt --valid-source TinyStories-valid.txt --out-dir data/tinystories --train-bytes 20000000 --valid-bytes 2000000` |
| `train-tokenizer` | the training slice only | `data/stories/tokenizer.json` | `--input data/tinystories/train-20mb.txt --vocab 4096 --out data/stories/tokenizer.json` |
| `encode` | a slice and the tokenizer | `*.tokens.bin` and `*.tokens.json` | `--tokenizer data/stories/tokenizer.json` (`--input` and `--out` are required) |

Every command prints what it did and returns a non-zero exit code with a message for a missing file, a bad argument, an empty slice, a vocabulary size outside 258 to 65,535 or a tokenizer file whose identity does not match its merges.

## Slices

Cuts fall after an `<|endoftext|>` line; a story is never split. Copying stops after the first story that reaches the byte limit, so a slice is a little over the limit. The validation slice is made first and its story hashes (SHA-256 of the story text without the separator line) are kept; a training story with the same hash is skipped, so training never contains a validation story. Duplicates inside the training slice are only counted. The command streams both files and holds one story in memory (peak working set about 47 MiB).

| Slice | Bytes | Stories | SHA-256 |
|---|---|---|---|
| `data/tinystories/train-20mb.txt` | 20,000,124 | 22,175 | `50329eb7424c1248277134dfdadc8d0d8b81ae94d5c744b3bf6d07fa05908ee5` |
| `data/tinystories/valid-2mb.txt` | 2,000,237 | 2,386 | `31b7e889de036f09b106191e85648d96eb7349b9133f3dc4ec43eb6ec8c1eaa0` |

- Duplicates removed from training because they are in validation: **0**. Duplicates inside the training slice: **0**.
- Because there were none, the output is identical, byte for byte, to the slices first made by hand (hashes recorded in [story-info.md](../../story-info.md)); the command says so when it runs with the default limits.
- The slices are the first stories of each file, not a random sample.

## Tokenizer

Byte-level BPE (`Llm.Stories.Core/Tokenization/`), trained on the training slice only and then frozen.

- **Ids:** 0 to 255 are the raw bytes, 256 is `<|endoftext|>`, merges are 257 and up in the order they were learned. Vocabulary 4,096 means 3,839 merges.
- **Pieces:** text is cut into pieces before any merge, and a merge never crosses a piece boundary. A piece is a run of letters, a run of digits or a run of other visible characters, each with at most one leading space; or a run of whitespace (when a space ends the run and a word follows, that space goes with the word). The literal `<|endoftext|>` is its own piece. Capitals, punctuation, newlines and any UTF-8 text are kept, since the base is bytes.
- **Training:** distinct pieces and their frequencies are counted once; each step merges the most frequent pair, ties going to the numerically smallest `(left, right)`; it stops at the vocabulary size or when no pair occurs twice. Same input and settings give an identical file (checked: two runs give the same bytes).
- **Settings and result:** vocabulary 4,096 (3,839 merges), trained on `train-20mb.txt`.
  - Identity (SHA-256 over the end id and the merges, recomputed on load): `97a43231f06fd6c41de92d33a6f386713cc21504733282332dc4e878c0a29530`
  - Training time: about 1.4 s.
- **File:** `tokenizer.json` holds the format version, vocabulary size, end id, identity and the merges as `[left, right]` pairs. Editing a merge makes loading fail.
- **Decoding** can end inside a UTF-8 character; the incremental decoder holds the incomplete bytes until the next token.

## Token files

`train.tokens.bin` and `valid.tokens.bin` are raw little-endian 16-bit ids with `<|endoftext|>` after every story. Each has a `.tokens.json` side file with the tokenizer identity, vocabulary size, end id, story count and token count, and the reader refuses a file whose identity differs from the loaded tokenizer. Both are ignored by git (`data/stories/*.bin`, `data/stories/*.tokens.*`).

| File | Stories | Tokens (with end tokens) |
|---|---|---|
| `train.tokens.bin` | 22,175 | 5,014,130 |
| `valid.tokens.bin` | 2,386 | 495,403 |

**Compression on the validation slice:** 3.987 characters per token (3.989 bytes per token), not counting the end tokens. The training slice gives 3.941.

## Checking it

`dotnet test` in `src/llm/` covers slicing, leakage, the piece rule, training, the file formats and the token-file reader on small fixture files. The tests in `RealDataTests` run on the real slices when `data/tinystories/` exists (they round-trip every story of both slices and check the slice hashes) and are skipped with a stated reason otherwise; leave them out with `--filter "Category!=RealData"`.

## Model (case 024)

`Llm.Stories.Core/Model/`: a decoder-only transformer like the 1,004-parameter one, with several blocks. Pre-LayerNorm, learned positions, causal multi-head attention without biases, GELU feed-forward with biases, a final LayerNorm and a **tied** output layer (the logits are the final LayerNorm output times `tok_emb` transposed, so the output layer adds no parameters). LayerNorm uses a biased variance and epsilon 1e-5, GELU the tanh approximation (the same two functions as `Llm.Core`'s `TensorOps`). The forward pass works on a whole batch as one `[batch x positions, d_model]` matrix per tensor, so each linear layer is one `IMatMul` call.

### Config chosen in case 022

| Field | Value |
|---|---|
| Blocks | 4 |
| d_model | 128 (8 heads of 16) |
| Feed-forward | 512 |
| Context | 128 |
| Vocabulary | 4,096 (the tokenizer above) |

`dotnet run --project src/llm/stories/Llm.Stories.Trainer -- params` prints the per-tensor counts for any config (`--blocks --d-model --heads --ff --context --vocab`); the numbers are always computed from the config. For the config above:

| Tensor | Shape | Parameters |
|---|---|---|
| `tok_emb` | [4096, 128] | 524,288 |
| `pos_emb` | [128, 128] | 16,384 |
| per block `block{n}.ln1.gain`, `.ln1.bias` | [128] each | 256 |
| `block{n}.attn.wq`, `.wk`, `.wv`, `.wo` | [128, 128] each | 65,536 |
| `block{n}.ln2.gain`, `.ln2.bias` | [128] each | 256 |
| `block{n}.ffn.w1`, `.b1` | [128, 512], [512] | 66,048 |
| `block{n}.ffn.w2`, `.b2` | [512, 128], [128] | 65,664 |
| one block, total | | 197,760 |
| `ln_f.gain`, `ln_f.bias` | [128] each | 256 |
| **total (4 blocks)** | | **1,331,968** |

File order: `tok_emb`, `pos_emb`, the twelve tensors of block 0 in the order above, then block 1, 2 and 3, then `ln_f.gain`, `ln_f.bias`.

### Initialization

`init-weights` (or `StoriesWeights.CreateRandom`) draws weights from a normal distribution with standard deviation 0.02 using a seeded SplitMix64 generator, so the same seed gives identical weights. `attn.wo` and `ffn.w2`, which write into the residual stream, are also scaled by `1 / sqrt(2 x blocks)`. LayerNorm gains are 1, all biases 0.

### Weights file

`STRY` magic, format version (`int32`), header length (`int32`), a UTF-8 JSON header (config, tokenizer identity, tensor names and shapes in file order), then every tensor as little-endian `float32`, nothing after the last value (about 5.1 MiB for the config above). Loading checks the magic, the version, that the config is valid and the tensor list matches it, that the byte count is exact, and that the tokenizer identity equals the one the caller passes; each mismatch has its own message. `data/stories/*.bin` is ignored by git.

```
dotnet run --project src/llm/stories/Llm.Stories.Trainer -- init-weights --seed 42 --out data/stories/weights-init.bin
```

This uses the identity of `data/stories/tokenizer.json` and writes random, untrained weights.

### Memory for a training batch (16 windows of 128 tokens, config above)

| | MiB |
|---|---|
| weights | 5.1 |
| gradients | 5.1 |
| Adam state (two moments) | 10.2 |
| activations kept for the backward pass | 130.2 |
| backward work buffers | 47.0 |
| **together** | **about 198** |

Measured by `MemoryTests` (the estimate printed by `params --batch 16` matches the allocation to 2%). A training step needs well under 1 GiB.

### Checking it

The backward pass is hand-written (`Llm.Stories.Trainer/Training/StoriesBackward.cs`) and gated by finite-difference checks, one per parameter tensor, on tiny configs of 1, 2 and 3 blocks and batches of more than one window (`GradientCheckTests`). See `.github/notes/note-024.md` for the method, the floor used for float noise, and a second check against a double-precision numeric gradient. Golden vectors for the forward pass come from `src/llm/tests/reference/export_stories_golden.py` (pure Python, no packages) and are checked in.

## Training and results (case 025)

### Commands (from the repository root, in this order)

```
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- make-slices
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- train-tokenizer
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- encode --input data/tinystories/train-20mb.txt --out data/stories/train.tokens.bin
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- encode --input data/tinystories/valid-2mb.txt --out data/stories/valid.tokens.bin
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- train --steps 12000 --lr 0.002 --seed 42 --managed
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- generate --prompt "Once upon a time, a little dog" --seed 42 --managed
dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- copy-check --text-file <generated text>
```

`train` writes `data/stories/weights.bin` (5.3 MB, only when all steps finish), a checkpoint `data/stories/checkpoint.ckpt` (16 MB: weights and Adam's two moments, written every 5 minutes, on Ctrl+C and at the end, atomically) and a CSV log `data/stories/train-log.csv`. Stop it with Ctrl+C (or `--max-minutes`) and run the same command with `--resume` to continue; `--managed` makes the resumed run equal an uninterrupted one bit for bit on one machine (the native multiply is about 30% faster but is not covered by that guarantee). `--help`-style usage is printed by running the program with no arguments. A divergence (non-finite loss, gradient norm or weight) stops the run, names the step and writes no weights file.

### What was run

| | |
|---|---|
| Data | `data/tinystories/train-20mb.txt` (22,175 stories, 5,014,130 tokens) and `valid-2mb.txt` (2,386 stories, 495,403 tokens); hashes and the tokenizer (4,096 tokens, identity `97a43231…9530`) as above |
| Model | 4 blocks, d_model 128, 8 heads, feed-forward 512, context 128, vocabulary 4,096: **1,331,968 parameters** |
| Seed | 42 (initialization and the training windows) |
| Batch | 16 windows of 128 + 1 tokens (2,048 tokens per step); 12,000 steps = 24,576,000 tokens, about 4.9 passes over the slice |
| Optimizer | Adam, beta1 0.9, beta2 0.999, epsilon 1e-8, no weight decay; global gradient-norm clip 1.0 |
| Schedule | linear warm-up for 300 steps (5%) to a peak learning rate of **2e-3**, then cosine decay to 2e-4 (0.1 x peak) at the last step |
| Validation | 64 fixed, evenly spaced windows of the validation token file (8,192 predicted tokens), every 250 steps |
| Multiply | managed (`--managed`), 16 threads |
| Machine | Intel Core i7-1360P laptop (12 cores, 16 threads), 16 GB RAM, Windows 11, no GPU |

The run was one uninterrupted session, started with `--out`, `--checkpoint` and `--log-csv` pointing into `data/stories/run-12000/` and then moved to the default paths (case 032), so the files are byte for byte what the run wrote. The earlier 6,000-step run (case 025) was made in two pieces on purpose, to exercise resume on real data (`--max-minutes 8` stopped it at step 1292, then `--resume` finished it).

**Peak learning rate.** Five short runs of 400 steps (same seed, same schedule shape) were compared by their final validation loss: 5e-4 gave 4.376, 1e-3 gave 4.081, **2e-3 gave 3.932**, 3e-3 gave 4.216 and 6e-3 gave 4.373. They are single runs, so the ranking between neighbours is noisy; 2e-3 was used for the full run.

### Result

| Step | Training loss (last report) | Validation loss |
|---|---|---|
| 0 | | 8.3382 |
| 250 | 4.5243 | 4.4432 |
| 500 | 3.8629 | 3.8843 |
| 1000 | 3.2829 | 3.3459 |
| 1500 | 2.9957 | 3.1026 |
| 2000 | 2.8683 | 2.9429 |
| 3000 | 2.6246 | 2.7611 |
| 4000 | 2.5347 | 2.6536 |
| 5000 | 2.4334 | 2.5942 |
| 6000 | 2.3407 | 2.5256 |
| 7000 | 2.2980 | 2.4768 |
| 8000 | 2.2585 | 2.4314 |
| 9000 | 2.1927 | 2.4013 |
| 10000 | 2.1797 | 2.3733 |
| 11000 | 2.1703 | 2.3574 |
| 12000 | 2.1294 | **2.3519** |

The full log (every 50 steps, validation every 250) is `data/stories/train-log.csv`; the table shows a selection.

- Final validation loss **2.3519** (perplexity about 10.5) against 8.3382 at the start and the uniform guess `ln(4096) = 8.3178` (perplexity 4,096). The validation loss was still falling slowly at the end (2.3733 at step 10,000, 2.3574 at 11,000), partly because the learning rate was decaying. It stays above the training loss by 0.22 at the last step, so the model fits the slice a little better than unseen stories, but it is not overfitting badly after about 4.9 passes.
- Elapsed 1 hour 31 minutes 26 seconds in one uninterrupted session (the run was not stopped or resumed). Speed fell from about 7,500 tokens per second early on to about 3,600 later (4,480 averaged over the session), probably laptop throttling or other load, so the elapsed time is not a clean measure of the model's cost. Peak working set **265 MiB**. The 24.6M tokens are inside the 10M to 30M range estimated in case 022.
- `data/stories/weights.bin` has SHA-256 `421b77db46aa0a914242f8490124b8258e6cd1bcc34d01a3da8d437c22a15cc8`. The command above and the seed should reproduce it on this machine (not re-run in full to confirm; the equality of a stopped and resumed run with an uninterrupted one is tested on a tiny model); another CPU may differ in the last bits.

**Earlier run (case 025, 6,000 steps).** The same settings with `--steps 6000` (about 2.45 passes, 36 minutes) ended at validation loss **2.5208** (perplexity 12.4) and training loss 2.3301, a gap of 0.19. Doubling the steps cut the validation loss by 0.17 and the gap grew only to 0.22, so the 6,000-step model was limited by how long it was trained, not by the amount of data. Both runs used the same 20 MB slice and tokenizer. The older weights, checkpoint and log are kept (ignored by git) in `data/stories/run-6000/`; its weights have SHA-256 `f61ed76c5d4b20089cc527049ccbe0b614093436027fa192c74223634e786c35`. The two learning-rate schedules differ (the cosine decay is stretched over 12,000 steps), so the two logs are not the same curve cut at different points.

### Fixed-prompt generation

Settings for all: seed 42, temperature 0.8, top-k 40, at most 200 tokens, stop at the end-of-story token. The text after the prompt is checked against the 20 MB training slice with `copy-check` (every 40-character window searched in the slice, then extended). The prompts and settings are the same as for the 6,000-step run.

**1. "Once upon a time, a little dog"** (200 tokens, stopped by the token limit; copy check: 81 of 743 windows found, longest copied passage 76 characters, " was a little boy named Tim. Tim loved to play with his toys and run around ")

> Once upon a time, a little dog named Max was a little boy named Tim. Tim loved to play with his toys and run around with his friends. One day, Tim found a shiny shiny magnet on the ground. He picked it up and showed it to his friends. They all got it and showed it to Tim.
> As they were searching, they saw a soft ball and the boy was sad. "We can't play with your magnet," Tim said. "Let's find it." They looked around and saw a boy with a toy on the ground. Tim thought it was a way to play with.
> Just then, Tim's friend, a little bird named Sue, saw that the bracelet was not moving. "It's not nice to talk to you," Tim said. Sue took the bracelet and showed it back to Tim. "Thank you, Tim! You are a good friend!" they said.
> Tim gave Sue some of his magnet and they both had a lot of fun playing together.

**2. "One day, a girl named Lily"** (110 tokens; 40 of 420 windows found, longest 57 characters, ". From that day on, Lily always listened to her mom and n")

> One day, a girl named Lily went to the park with her mom. She saw a big tree and decided to climb it. But before she climbed the tree, she fell! Lily got upset and didn't know what to do.
> Lily's mom saw her and picked her up. She told Lily to wait and put her toys in the trash. They all picked up all the trash and started to play together. Lily was so happy and forgot all about her disgusting leg. From that day on, Lily always listened to her mom and not wander around the park.

**3. "The sun was shining and"** (87 tokens; 26 of 327 windows found, longest 50 characters, "The little girl learned a valuable lesson that day")

> The sun was shining and the sun was shining brightly in the sun.
> The little girl was so happy and she smiled, no longer wanted to go back home. So, she started walking, but the sun was so bright and warm.
> When she got home, her mom was so happy to be outside. The little girl learned a valuable lesson that day - if we help, we can stay back and look for more fun we wanting together.

**4. "Tom and his mom went to the park"** (117 tokens; 28 of 482 windows found, longest 58 characters, " played on the swings and the slide. They laughed and had ")

> Tom and his mom went to the park with their mom. They played on the swings and the slide. They laughed and had fun. They played with their ball and had fun. But then, something bad happened. The wind was big and too strong. Tom and his mom were happy to see his mom. They thanked his mom for the fun too. They went back home and went home with their mom and dad. They hoped that they would never forget their lesson. They were very lucky and proud of their dad. They learned that it was not so old and that they should always play with toys and baths.

**5. "There was a big, red"** (73 tokens; 0 of 239 windows found)

> There was a big, red cake. Lily was so excited! She ran to the cake and found a big cake. She opened it and found a big cake. Lily saw a small piece of cake. She was so excited! She ran to her mom and said, "Thank you, mom! I was so proud of you!" The cake was so delicious, and they went inside.

**6. Greedy decoding (`--top-k 1`) of prompt 1** (200 tokens, stopped by the token limit; 148 of 807 windows found, longest 68 characters, ". They felt the wind in their hair and the sun on their faces. They ")

> Once upon a time, a little dog named Max was playing in the park. He saw a big tree and wanted to climb it. Max wanted to climb the tree, but he was too fast.
> Max's friend, a little girl named Lily, saw him and said, "Max, can you help me climb the tree?" Max barked and wagged his tail. Lily was happy and said, "Yes, I can help you." They climbed the tree and climbed the tree. They climbed the tree and climbed down the tree. They climbed the tree and climbed down. They climbed the tree and climbed down. They climbed higher and higher. They felt the wind in their hair. They felt the wind in their hair and the sun.
> They felt the wind in their hair and the sun on their faces. They felt the wind in their hair and the sun on their faces. They felt the wind in their hair and the sun on their faces. They felt the wind in their hair and the sun on their faces. They felt

**Copy check, stated plainly:** with sampling, the five outputs share 50 to 76 characters in a row with the training slice, and one of the five has no 40-character window in common at all. Together 175 of 2,211 windows (7.9%) were found in the slice, against 33 of 1,842 (1.8%) for the 6,000-step model on the same prompts, so **the longer run copies more**, as expected after about five passes over the same stories. Most hits are still short, common phrases (children's-story boilerplate such as "had a lot of fun" or "learned a valuable lesson"), but the longest passage grew from 62 to 76 characters, and the longest hit (prompt 1) is a whole sentence pair from a training story. Greedy decoding copies more again (18.3% of windows against 14.7%) and now falls into a loop ("They felt the wind in their hair and the sun on their faces." four times in a row). A hit is information, not a failure: this model was not checked for memorization beyond these six texts.

**Do the stories read better?** The validation loss says the model predicts unseen stories better. By eye, the difference on six samples is small: the text stays in one setting a little longer (the park, the cake), but it still changes characters mid-sentence ("a little dog named Max was a little boy named Tim"), repeats ("found a big cake" twice) and contradicts itself. Six texts are not enough to say more.

### Honest limits

- It **only continues stories** in the style of TinyStories (short stories for young children, simple words). It is **not a chatbot**: it does not follow instructions, answer questions or keep a conversation, and any prompt that is not the start of a story gives story-like text anyway.
- It is **small** (1.3 million parameters, a 5 million token slice seen about five times, about 1.5 hours of training on a laptop). The sentences are mostly grammatical, but the stories **drift off topic**, repeat words and phrases ("the man and the man"), contradict themselves and have no real plot or consistent characters, as the samples above show. The greedy sample loops on one sentence, and the longer run copies more passages from the slice than the 6,000-step one (see the copy check above).
- The numbers are from one run with one seed on one machine (plus the earlier 6,000-step run for comparison), a single learning-rate comparison of five short runs, and six generated texts. They show that the process works and what a model of this size learns; they are not a benchmark.
- The data are TinyStories (Eldan and Li), license `cdla-sharing-1.0` (Community Data License Agreement, Sharing, version 1.0). Keep this notice with any copy or write-up of these experiments. Only the first 20 MB of the training file and 2 MB of the validation file were used.

### Weights policy

`weights.bin` (5.3 MB), `checkpoint.ckpt` (16 MB), the token files and `train-log.csv` are ignored by git (`data/stories/*.bin`, `*.ckpt`, `*.tokens.*`, `train-log*.csv`). The commands above produce them from the two TinyStories files; `tokenizer.json` is committed. Whether to commit `weights.bin` (5.3 MB) is a separate decision for the repository owner.
