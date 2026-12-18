# How the tiny LLM works

This project visualizes a real decoder-only transformer small enough to see in full: <span style="color:red;font-weight:600">1,004 parameters</span>, every one of which can be shown on screen. This file explains what the model does, how it is trained, how the most important classes work, how the UI shows it, and how to run it.

Deeper dives: [calc.md](calc.md) walks the forward pass with numbers, and [training.md](training.md) explains training and backpropagation in detail.

**Colors used in this document** (same idea as `calc.md` and `training.md`):

- <span style="color:green;font-weight:600">green</span>: parameters and tensors (the things that are learned)
- <span style="color:orange;font-weight:600">orange</span>: key terms and values
- <span style="color:yellow;font-weight:600">yellow</span>: formulas
- <span style="color:red;font-weight:600">red</span>: important results, rules and warnings

Status: the model engine (`Llm.Core`), the API, the trainer (`Llm.Trainer`) and the UI exist. `data/weights.json` holds weights trained on a small toy grammar (see `data/README.md` for the exact command, losses and a sample), so <span style="color:red;font-weight:600">generated text is only plausible in that narrow domain</span>. The Training section of the UI starts a run on the server through a SignalR hub and shows the loss curve, the weights and the generated text as they change.

**Contents**

1. [What the model does](#1-what-the-model-does)
2. [How it is trained](#2-how-it-is-trained)
3. [The most important classes](#3-the-most-important-classes)
4. [The UI](#4-the-ui)
5. [Running it](#5-running-it)
6. [How correctness is checked](#6-how-correctness-is-checked)
7. [Limits](#7-limits)
8. [Glossary](#8-glossary)

---

## 1. What the model does

The model has one job: given some text, <span style="color:orange;font-weight:600">predict the next character</span>. Generating text means repeating that job: predict a character, append it, predict again.

| Setting | Value |
|---|---|
| Tokens | <span style="color:orange;font-weight:600">28</span> characters: `a-z`, space, period |
| `d_model` (size of each vector) | <span style="color:orange;font-weight:600">8</span> |
| Context length | <span style="color:orange;font-weight:600">16</span> characters |
| Blocks | <span style="color:orange;font-weight:600">1</span> |
| Attention heads | <span style="color:orange;font-weight:600">2</span>, each of size 4 |
| Feed-forward | 8 -> 20 -> 8 |
| Parameters | <span style="color:red;font-weight:600">1,004</span> (computed from the shapes, never hardcoded) |

### The path of one prediction

Take the input `the ` (4 characters). The forward pass runs these steps. Every step is recorded in the trace, so the UI can show it. The numbers for each step are worked out by hand in [calc.md](calc.md).

1. **Tokenize.** Each character becomes an id from 0 to 27.
2. **Embed.** Each id looks up a row of 8 numbers in <span style="color:green;font-weight:600">`tok_emb`</span> (what the character is). Each position looks up a row in <span style="color:green;font-weight:600">`pos_emb`</span> (where it is). The two rows are added. The result is a 4 x 8 table, one vector per character.
3. **LayerNorm (`ln1`).** Each vector is rescaled to mean 0 and variance 1, then multiplied by a learned <span style="color:green;font-weight:600">gain</span> and shifted by a learned <span style="color:green;font-weight:600">bias</span>. This keeps the numbers in a stable range.
4. **Attention.** Each position builds three vectors from its normalized vector: a query <span style="color:orange;font-weight:600">Q</span> ("what am I looking for"), a key <span style="color:orange;font-weight:600">K</span> ("what do I contain") and a value <span style="color:orange;font-weight:600">V</span> ("what I hand over if chosen"). This is a matrix multiply with <span style="color:green;font-weight:600">`wq`, `wk` and `wv`</span>.
   - The 8 columns are split into 2 heads of 4 columns. Each head works separately.
   - Scores are <span style="color:yellow;font-weight:600">Q × Kᵀ / √4</span>. Row `i`, column `j` says how much position `i` cares about position `j`.
   - The <span style="color:orange;font-weight:600">causal mask</span> replaces every score where `j > i` with -1e9, so <span style="color:red;font-weight:600">a position cannot see the future</span>. After softmax those become 0.
   - Softmax turns each row into weights that sum to 1. The head output is the weighted mix of the V vectors.
   - The two head outputs are placed side by side and multiplied by <span style="color:green;font-weight:600">`wo`</span>.
5. **Residual connection.** The attention output is added back to the block input (`resid1`). <span style="color:red;font-weight:600">The block adds to the information instead of replacing it.</span>
6. **LayerNorm (`ln2`), then feed-forward.** Each vector goes through `8 -> 20` (with bias), the GELU activation, then `20 -> 8` (with bias). Attention mixes information between positions. The feed-forward step transforms each position on its own.
7. **Second residual (`resid2`).**
8. **Final LayerNorm (`ln_f`).**
9. **Output projection.** The 8-number vector is multiplied by the transpose of `tok_emb`, giving 28 numbers, the <span style="color:orange;font-weight:600">logits</span>, one per possible next character. This reuse of `tok_emb` is called <span style="color:orange;font-weight:600">tied embeddings</span> and saves <span style="color:red;font-weight:600">224 parameters</span>.
10. **Softmax.** Logits become 28 probabilities that sum to 1. <span style="color:red;font-weight:600">Only the last position's row is used to pick the next character.</span> The other rows are still computed, and are what training learns from.

### Where the 1,004 parameters live

| Tensor | Shape | Count |
|---|---|---|
| <span style="color:green;font-weight:600">`tok_emb`</span> | 28 x 8 | 224 |
| <span style="color:green;font-weight:600">`pos_emb`</span> | 16 x 8 | 128 |
| <span style="color:green;font-weight:600">`block0.ln1.gain`, `.bias`</span> | 8, 8 | 16 |
| <span style="color:green;font-weight:600">`block0.attn.wq`, `wk`, `wv`, `wo`</span> | 8 x 8 each | 256 |
| <span style="color:green;font-weight:600">`block0.ln2.gain`, `.bias`</span> | 8, 8 | 16 |
| <span style="color:green;font-weight:600">`block0.ffn.w1`, `b1`</span> | 8 x 20, 20 | 180 |
| <span style="color:green;font-weight:600">`block0.ffn.w2`, `b2`</span> | 20 x 8, 8 | 168 |
| <span style="color:green;font-weight:600">`ln_f.gain`, `.bias`</span> | 8, 8 | 16 |
| **Total** | | <span style="color:red;font-weight:600">**1,004**</span> |

The app computes these counts from the config at runtime (`ParameterSpec`) and serves them from `GET /api/model`. The table above is only for reading.

### Generation

`Sampler` turns the 28 probabilities into one chosen character:

- <span style="color:orange;font-weight:600">Temperature</span> divides the logits before softmax. Below 1 makes the top choice more dominant, above 1 flattens the distribution. Temperature 0 always picks the most likely character.
- <span style="color:orange;font-weight:600">Top-k</span> keeps only the k most likely characters and sets the rest to 0 before choosing. Top-k of 1 is the same as always picking the most likely one.
- <span style="color:orange;font-weight:600">Seed</span> makes the random draw repeatable. <span style="color:red;font-weight:600">The same prompt, settings and seed always give the same text.</span>

If the text grows beyond 16 characters, only the last 16 are fed to the model (a <span style="color:orange;font-weight:600">sliding window</span>).

## 2. How it is trained

An untrained model has random weights, so its predictions are noise. Training adjusts the <span style="color:green;font-weight:600">1,004 numbers</span> until the model predicts the next character of the training text well. The full explanation, including every step of the backward pass, is in [training.md](training.md). This section is the short version.

### Data

A small toy-grammar corpus in `data/corpus.txt`, written by `make-corpus`: all <span style="color:orange;font-weight:600">240</span> distinct sentences of a tiny grammar (`the cat ran.`, `a fox hid away.`), one per line, in a seeded random order. The last 10% are held out for <span style="color:orange;font-weight:600">validation</span>. The model can only become plausible in that narrow domain, and the UI says so.

Each training example is a window of <span style="color:orange;font-weight:600">17</span> characters: 16 are the input and the next 16 (shifted by one) are the targets. Some windows start at a sentence start, because the prompt in the UI starts at position 0. Most start anywhere (<span style="color:orange;font-weight:600">80%</span> of windows by default), because generation slides its 16-character context and then sees text that does not start at a sentence start. At every position the <span style="color:orange;font-weight:600">target</span> is the next character. For the window `the cat` the model learns `t -> h`, `th -> e`, `the -> space`, and so on. One forward pass trains all positions at once, which is why the causal mask matters: <span style="color:red;font-weight:600">position `i` must not peek at the answer at position `i+1`</span>.

### The loop

Repeat <span style="color:orange;font-weight:600">6,000</span> times by default:

1. **Forward pass** on a batch of 16 windows, giving probabilities for every position.
2. **Loss.** Cross-entropy: for each position, take <span style="color:yellow;font-weight:600">−ln(probability given to the correct next character)</span>, and average. A perfect guess gives 0. Guessing uniformly among 28 characters gives <span style="color:red;font-weight:600">ln 28 ≈ 3.33</span>, which is where an untrained model starts.
3. **Backward pass (backpropagation).** Using the chain rule, compute the <span style="color:orange;font-weight:600">gradient</span>: for every one of the 1,004 parameters, how much the loss would change if that parameter increased a little.
4. **Optimizer step.** Move each parameter a small step in the direction that lowers the loss. The optimizer is <span style="color:orange;font-weight:600">Adam</span> (learning rate 0.01), with the gradient scaled down if its length goes above 1 (<span style="color:orange;font-weight:600">gradient clipping</span>).
5. Every 100 steps the trainer reports the loss on the training and the validation sentences. The hub `/hubs/training` streams the same run to the browser: the loss, the step number, a snapshot of the weights and a generated sample, every 50 steps by default, so the UI can show the loss curve and the weights changing. <span style="color:red;font-weight:600">It trains a private copy in memory and never touches `data/weights.json`.</span>

Result of the committed run: loss <span style="color:red;font-weight:600">3.332</span> before training, <span style="color:green;font-weight:600">0.3956</span> on training sentences and <span style="color:green;font-weight:600">0.4373</span> on validation sentences afterwards. The loss cannot reach 0, because the grammar itself is random (which noun, which verb).

### Decisions already made

- Training is written in <span style="color:orange;font-weight:600">C#</span> in `Llm.Trainer`, with <span style="color:orange;font-weight:600">hand-written backpropagation</span>. There is no ML framework.
- Backpropagation reuses the model definition in `Llm.Core`, so there is one source of truth for the math.
- <span style="color:red;font-weight:600">Every backward pass must be verified with finite-difference gradient checks</span>: nudge a parameter by a tiny amount, measure how the loss actually changes, and compare with the computed gradient. Hand-written backprop is not trusted until this passes. The checks run in `dotnet test`, one per tensor.
- <span style="color:red;font-weight:600">Trained weights are only committed if they were produced by a documented, reproducible training command</span> (fixed seed, fixed corpus).

### Commands

Run from the repository root:

- `dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt` writes the corpus.
- `dotnet run --project src/llm/tiny/Llm.Trainer -- train --seed 42 --corpus data/corpus.txt --out data/weights.json` trains from seeded random weights (defaults: 6000 steps, learning rate 0.01, batch 16) and writes `data/weights.json`. It takes about <span style="color:orange;font-weight:600">15 seconds</span>, prints the losses, a sample and a grammar check, and gives the same file for the same arguments on the same platform.
- `dotnet run --project src/llm/tiny/Llm.Trainer -- init-weights --seed 42 --out data/weights.json` writes seeded random weights without training. <span style="color:red;font-weight:600">It is only for tests and demos</span>, and while those weights are in place the app's "trained on a toy grammar" notes are wrong.

## 3. The most important classes

Most of these are in `src/llm/tiny/Llm.Core`, which has no web dependencies. <span style="color:red;font-weight:600">`Llm.Core` is the single source of truth for model math. The API and UI never recompute it.</span>

### `Transformer` (`Model/Transformer.cs`)

The model itself. `Forward(tokens, trace?, options?)` runs the steps from section 1 and returns a `ForwardResult` with logits and probabilities for every position. It throws if the input is empty or longer than the context.

The trace is an optional argument to the same method, not a separate code path, so the traced and untraced results <span style="color:red;font-weight:600">cannot drift apart</span>. Generation passes no trace to stay fast. `POST /api/forward` passes one.

### `ForwardTrace` (`Model/ForwardTrace.cs`)

An ordered list of named, shaped tensors, one per intermediate value. <span style="color:orange;font-weight:600">Names are stable</span> so the UI can highlight by name. For example: `tok_embedding`, `pos_embedding`, `block0.ln1`, `block0.attn.head0.q`, `block0.attn.head0.weights`, `block0.ffn.act`, `block0.resid2`, `logits` and `probabilities`. The UI renders traces. It never recomputes them.

### `ForwardOptions` (`Model/`)

Optional switches for one forward pass. <span style="color:orange;font-weight:600">`AblatedHeads`</span> lists heads whose output is replaced with zeros, so that head adds nothing to the residual stream. An unknown head number throws. This is how the Experiments screen switches a head off.

### `ModelConfig` and `ParameterSpec` (`Model/`)

`ModelConfig` is the one place that defines the sizes (vocabulary, `d_model`, context, heads, feed-forward width). It validates that `d_model` divides evenly by the heads.

`ParameterSpec` builds the ordered list of named tensors and their shapes from the config. Parameter counts are the product of each shape, so changing the config changes every count with <span style="color:red;font-weight:600">no hardcoded numbers</span>. `ParamNames` holds the stable tensor names.

### `ModelWeights` (`Model/ModelWeights.cs`)

The 1,004 parameters as named, shaped tensors.

- `FromJson` / `ToJson` read and write `weights.json`. Loading fails clearly on a missing tensor, a wrong shape or an unknown name.
- `CreateRandom(config, seed)` makes seeded random weights: Gaussian values with standard deviation 0.2, LayerNorm gains of 1 and biases of 0.
- <span style="color:orange;font-weight:600">`WithValue`</span> returns a copy with one weight changed. The original is never modified. This is how the Experiments screen edits a single weight.

### `Tensor` and `TensorOps` (`Tensors/`)

`Tensor` is a shape plus a flat, row-major `float[]`. `TensorOps` holds the math: matrix multiply, transpose, add, softmax (max-subtracted, so large logits do not overflow), LayerNorm (epsilon 1e-5), GELU (tanh approximation), causal mask, and the slice, concat and gather helpers used for heads and embedding lookup. <span style="color:red;font-weight:600">Operations never modify their inputs.</span>

### `ITokenizer` and `CharTokenizer` (`Tokenization/`)

`ITokenizer` is what the model depends on, so a word-piece tokenizer could replace the character one later. `CharTokenizer` maps `a-z` to 0-25, space to 26 and period to 27. Input is lowercased. Any other character is rejected, and `FindUnsupported` reports its index so the API can return a precise error.

### `Sampler` and `DeterministicRandom` (`Sampling/`)

`Sampler.Distribution` applies temperature and top-k to logits. `Sampler.Generate` runs the generation loop lazily and yields one `GenerationStep` per character, containing the chosen token and the full distribution it was drawn from. `POST /api/generate` streams these.

`DeterministicRandom` is a small SplitMix64 generator used instead of `System.Random`, so <span style="color:red;font-weight:600">a given seed produces the same sequence on every .NET version</span>. The trainer uses it too, for the window sampling.

### The trainer (`Llm.Trainer`)

Console project with the training code. It reads the model from `Llm.Core` and adds only what training needs.

| Class | File | What it does |
|---|---|---|
| `ToyGrammar` | `Corpus/ToyGrammar.cs` | Generates the 240 sentences of the grammar in a seeded order |
| `CorpusData` | `Corpus/CorpusData.cs` | Holds the corpus as one token stream, splits training from validation, cuts and samples 17-character windows |
| `Backward` | `Training/Backward.cs` | Cross-entropy loss and the hand-written backward pass. Runs the real forward pass in trace mode and reads the activations |
| `ModelGradients` | `Training/ModelGradients.cs` | One gradient tensor per parameter, same names and shapes as `ParameterSpec`. Global-norm clipping and a finite check |
| `Adam` | `Training/Adam.cs` | The optimizer. Keeps two running averages per parameter and updates the weights in place |
| `TrainingLoop` | `Training/TrainingLoop.cs` | The loop: sample a batch, backward, clip, Adam step, report progress. Stops early on cancellation or when the loss is not a finite number |
| `Cli` | `Cli.cs` | The `make-corpus`, `train` and `init-weights` commands |

### The API layer (`Llm.Api`)

A thin layer over `Llm.Core`: `ModelService` loads the weights at startup and holds the `Transformer`, and the endpoints validate input, call `Llm.Core` and return JSON. <span style="color:red;font-weight:600">It contains no model math.</span> Samples are in `src/llm/tiny/Llm.Api/Llm.Api.http`.

| Endpoint | What it does |
|---|---|
| `GET /api/model` | Config, vocabulary and per-tensor parameter counts |
| `GET /api/weights` | All values, named and shaped |
| `POST /api/forward` | Text in, full trace out |
| `POST /api/generate` | Prompt, temperature, top-k, seed and steps in. NDJSON stream out, one step per line |
| `POST /api/experiment` | Text plus up to 8 modifications (`ablateHead`, `editWeight`, `swapToken`) in. `{ baseline, modified }` out, each in the `/api/forward` shape. <span style="color:red;font-weight:600">Runs on a temporary copy, so the loaded model never changes.</span> |
| `/hubs/training` (SignalR) | `Train(request)` returns a stream of `started`, `progress` and `completed` events. <span style="color:orange;font-weight:600">One run at a time</span>, on a private copy of the weights. Cancelling the stream stops the run within one step |

Invalid input returns <span style="color:orange;font-weight:600">400 ProblemDetails</span> with the field named under `errors`. The training hub reports failures as a `HubException` whose message names the field, the step or the missing corpus.

## 4. The UI

An Angular app in `src/client/tiny/` (standalone components, signals, Bootstrap CSS, no Angular Material). It is one page with these sections. Each section only renders what the server returned.

| Screen | Folder | What you see |
|---|---|---|
| Text input | `text-input/` | Type text, pick the prompt for the next steps |
| Parameter map | `param-map/` | All 1,004 parameters as colored cells on a <span style="color:orange;font-weight:600">canvas</span>, with a table fallback. Hover to see the tensor name and value |
| Pipeline | `pipeline/` | The forward pass step by step: embeddings, LayerNorm, Q/K/V, attention, residuals, feed-forward, logits |
| Attention | `attention/` | One SVG grid (heatmap) per head, showing weights or scores. The upper triangle is empty because of the causal mask |
| Probabilities | `probabilities/` | The 28 next-character probabilities as bars |
| Generate | `generate/` | Streams characters from `/api/generate` (read with `fetch`, cancel with `AbortController`) |
| Experiments | `experiments/` | Switch off a head, change one weight or replace one character, then compare baseline and modified probabilities side by side |
| Training | `training/` | Start, stop and reset a run. Loss curve (SVG), parameter map of the training copy, and generated samples as they improve |

Other pieces:

- `api/` has the typed HTTP client (`api.service.ts`), the NDJSON reader and the SignalR client for training (`training.service.ts`).
- `state/model.store.ts` and `training/training.store.ts` hold the shared state as signals.
- `theme/` switches between light and dark with `data-bs-theme`.
- <span style="color:red;font-weight:600">The UI never recomputes model math.</span> It draws what `/api/forward`, `/api/experiment` and the training hub send.
- It supports light and dark themes, phone widths and keyboard focus.

Planned, not built yet: a generation timeline.

## 5. Running it

Two processes. From the repository root:

```
dotnet run --project src/llm/tiny/Llm.Api      # API on http://localhost:5080
```

Then in `src/client/tiny/`:

```
npm start                                 # UI on http://localhost:4200, proxies /api and /hubs
```

Open <span style="color:orange;font-weight:600">http://localhost:4200</span>. The API serves the OpenAPI description at `/openapi/v1.json` in Development.

<span style="color:red;font-weight:600">Use a Release build of the API for live training.</span> A Debug build is about ten times slower (a full run takes about 21 seconds in Release).

## 6. How correctness is checked

- <span style="color:orange;font-weight:600">Golden tests</span> compare the C# forward pass with reference outputs from an independent float64 implementation (`src/llm/tests/reference/export_golden.py`), tolerance about <span style="color:yellow;font-weight:600">1e-5</span>.
- <span style="color:orange;font-weight:600">Gradient checks</span> (finite differences) are required before any backpropagation code is trusted. There is one test per parameter tensor.
- <span style="color:orange;font-weight:600">Determinism tests</span> check that the same seed gives the same generated text.
- <span style="color:orange;font-weight:600">Training tests</span> check that the committed corpus is what `make-corpus` writes and that the committed weights are a trained model (the grammar check).
- <span style="color:orange;font-weight:600">API tests</span> check that the endpoints return exactly what `Llm.Core` computes, and that the training hub streams the expected events.
- <span style="color:orange;font-weight:600">Client tests</span> (Karma) cover the components, stores and helpers.

Run before finishing a change:

- `dotnet test` in `src/llm/`
- `npm test -- --watch=false --browsers=ChromeHeadless` in `src/client/tiny/`
- `npx ng build` in `src/client/tiny/`

## 7. Limits

- <span style="color:red;font-weight:600">The model only knows the toy grammar.</span> Anything that is not a sentence like `the cat ran.` or `a fox hid away.` gives noise. 1,004 parameters cannot learn English.
- The vocabulary has 28 characters. Text with digits, capitals or other symbols is rejected (capitals are lowercased).
- The context is 16 characters. Longer text is cut to the last 16 when generating.
- Same seed and same platform give the same weights and the same text. <span style="color:orange;font-weight:600">Another operating system or CPU may differ in the last bit</span> of `MathF.Exp` and `MathF.Tanh`, so the losses should match to about three digits but the file bytes may not.
- The app runs locally only. There is no authentication and no hosting setup.

## 8. Glossary

| Term | Meaning |
|---|---|
| <span style="color:orange;font-weight:600">Token</span> | One unit of text. Here, one character |
| <span style="color:orange;font-weight:600">Embedding</span> | A row of numbers that stands for a token (`tok_emb`) or a position (`pos_emb`) |
| <span style="color:orange;font-weight:600">Logit</span> | A raw score for one possible next character, before softmax |
| <span style="color:orange;font-weight:600">Softmax</span> | Turns scores into probabilities that sum to 1 |
| <span style="color:orange;font-weight:600">Attention</span> | The step where a position gathers information from earlier positions |
| <span style="color:orange;font-weight:600">Head</span> | One independent attention computation. This model has 2 |
| <span style="color:orange;font-weight:600">Causal mask</span> | Blocks attention to later positions |
| <span style="color:orange;font-weight:600">Residual</span> | Adding a layer's output back to its input |
| <span style="color:orange;font-weight:600">LayerNorm</span> | Rescales each vector to mean 0 and variance 1, then applies a learned gain and bias |
| <span style="color:orange;font-weight:600">GELU</span> | The non-linear function in the feed-forward step |
| <span style="color:orange;font-weight:600">Tied embeddings</span> | The same matrix `tok_emb` is used to read tokens in and to score tokens out |
| <span style="color:orange;font-weight:600">Loss</span> | How surprised the model is by the correct answer. Lower is better |
| <span style="color:orange;font-weight:600">Gradient</span> | For each parameter, how much the loss changes if it increases a little |
| <span style="color:orange;font-weight:600">Backpropagation</span> | Computing all gradients by walking the forward pass in reverse |
| <span style="color:orange;font-weight:600">Adam</span> | The optimizer that turns gradients into weight updates |
| <span style="color:orange;font-weight:600">Validation loss</span> | The loss on sentences the model never trained on |
| <span style="color:orange;font-weight:600">Ablation</span> | Switching a part off (here, a head) to see what it contributed |
| <span style="color:orange;font-weight:600">Trace</span> | The recorded list of every intermediate value of one forward pass |
