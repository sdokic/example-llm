# How training works

This document explains how the 1,004 parameters of the tiny transformer get their values, including the hand-written backpropagation. It follows the code in `src/llm/tiny/Llm.Trainer/` and the notes in `data/README.md`. Class and file names are given so you can read the code next to the text.

**Colors used in this document** (same idea as `calc.md`):

- <span style="color:green;font-weight:600">green</span>: parameters and tensors (the things that are learned)
- <span style="color:orange;font-weight:600">orange</span>: key terms and values
- <span style="color:yellow;font-weight:600">yellow</span>: formulas
- <span style="color:red;font-weight:600">red</span>: important results, rules and warnings

**Contents**

1. [The idea in one paragraph](#1-the-idea-in-one-paragraph)
2. [The data](#2-the-data)
3. [The loss](#3-the-loss)
4. [The training loop](#4-the-training-loop)
5. [Backpropagation](#5-backpropagation)
6. [Gradient clipping and Adam](#6-gradient-clipping-and-adam)
7. [Proving the gradients are right](#7-proving-the-gradients-are-right)
8. [Reproducing the committed weights](#8-reproducing-the-committed-weights)
9. [Live training in the app](#9-live-training-in-the-app)
10. [Reading the numbers](#10-reading-the-numbers)

---

## 1. The idea in one paragraph

The model starts with random numbers. We show it a piece of text, ask it to predict every next character, and measure how surprised it was by the real answer (the <span style="color:orange;font-weight:600">loss</span>). Then we ask: *for each of the <span style="color:green;font-weight:600">1,004 parameters</span>, if I nudged it up a tiny bit, would the loss go up or down, and by how much?* That list of 1,004 answers is the <span style="color:orange;font-weight:600">gradient</span>, and computing it efficiently is <span style="color:orange;font-weight:600">backpropagation</span>. Finally the <span style="color:orange;font-weight:600">optimizer</span> (Adam) moves every parameter a small step in the direction that lowers the loss. Repeat <span style="color:red;font-weight:600">6,000 times</span>.

```
 random weights
      |
      v
 +-> sample 16 windows of 17 characters
 |        |
 |        v
 |   forward pass (Llm.Core, trace mode) --> probabilities
 |        |
 |        v
 |   loss = mean of -ln(p of the correct next character)
 |        |
 |        v
 |   backward pass (Backward.cs) --> gradient for each of the 1,004 parameters
 |        |
 |        v
 |   clip the gradient norm, then Adam update
 |        |
 +--------+      (6,000 times)
```

## 2. The data

### The corpus

`data/corpus.txt` has all 240 sentences of a small grammar (`make-corpus`, `ToyGrammar.cs`):

```
sentence := determiner noun verb [place] "."
```

Examples: `the cat ran.`, `a fox hid away.` The model can only become good at this narrow domain. That is by design: 1,004 parameters cannot learn English.

The last 10% of the lines (24 sentences) are <span style="color:orange;font-weight:600">validation</span>. The other 216 are <span style="color:orange;font-weight:600">training</span>. <span style="color:red;font-weight:600">The model never trains on the validation sentences</span>, so the validation loss tells us whether it learned the grammar or just memorized sentences.

### Windows

`CorpusData` joins the sentences with single spaces into one long stream of token ids. A **window** is 17 consecutive tokens (context length 16, plus one). From a window we get 16 training examples at once:

```
window : t h e _ c a t _ r a n . _ a _ d o g      (17 tokens)
input  : t h e _ c a t _ r a n . _ a _ d o        (first 16)
target : h e _ c a t _ r a n . _ a _ d o g        (last 16, shifted by one)
```

At each position the model must predict the target from the input tokens up to and including that position. The causal mask in attention guarantees position *i* cannot peek at later tokens, so all 16 predictions are valid in a single forward pass.

### Which windows are sampled

`CorpusData.SampleWindow` picks each training window one of two ways:

- <span style="color:orange;font-weight:600">20%</span>: start at a random sentence start (as the UI prompt does).
- <span style="color:orange;font-weight:600">80%</span>: start at a random position anywhere in the stream (`--any-start 0.8`).

Why the second kind exists: generation slides a 16-character context. After the first sentence, the model sees text that does *not* begin at a sentence start. <span style="color:red;font-weight:600">A model trained only on sentence-start windows wrote one good sentence and then noise.</span>

Sampling uses `DeterministicRandom`, seeded from the run seed, so the same seed always picks the same windows.

## 3. The loss

The forward pass ends in a softmax, so for each position we have a probability for each of the 28 characters. The loss for one position is

<span style="color:yellow;font-weight:600;font-size:18px">loss = −ln( p[correct next character] )</span>

- Probability 1.0 on the right answer gives loss <span style="color:green;font-weight:600">0</span>.
- Probability 0.5 gives <span style="color:orange;font-weight:600">0.69</span>.
- Probability 1/28 (a blind guess) gives ln 28 = <span style="color:red;font-weight:600">3.332</span>. This is the "uniform loss" shown as the starting line in the app.

The training loss is the mean of this over every predicted position of every window in the batch (`Backward.LossAndGradients`; the divisor `count` is the total number of predictions, 16 windows × 16 positions = <span style="color:orange;font-weight:600">256</span>). The unit is *nats per character*.

<span style="color:red;font-weight:600">The loss cannot reach 0 even for a perfect model</span>: after `the cat ` the verb is random among 5, so the best possible model is still uncertain there. The trained model reaches about <span style="color:green;font-weight:600">0.40</span> (training) and <span style="color:green;font-weight:600">0.44</span> (validation).

## 4. The training loop

`TrainingLoop.Train` in `src/llm/tiny/Llm.Trainer/Training/TrainingLoop.cs`:

1. **Initialize** with `ModelWeights.CreateRandom(config, seed)`. <span style="color:green;font-weight:600">Gain</span> tensors (LayerNorm scales) start at <span style="color:orange;font-weight:600">1</span>, <span style="color:green;font-weight:600">bias</span> tensors at <span style="color:orange;font-weight:600">0</span>, every other weight is Gaussian noise with standard deviation <span style="color:orange;font-weight:600">0.2</span>.
2. **Report step 0** (the random starting weights, loss close to 3.3).
3. For each step 1 to 6,000:
   1. Sample a batch of 16 windows.
   2. `Backward.LossAndGradients(weights, batch)` returns the batch loss and a gradient for every parameter.
   3. <span style="color:red;font-weight:600">If the loss or any gradient is not a finite number</span>, throw `TrainingDivergedException` naming the step.
   4. `gradients.ClipGlobalNorm(1.0)`.
   5. `adam.Step(weights, gradients)` updates the weights **in place**.
   6. Every `LogEvery` steps (and at the last step), compute the full training and validation loss and report progress.
4. Return the weights and the final losses.

Nothing is written to disk by the loop. The `train` CLI command writes `data/weights.json` afterwards, and the SignalR hub streams progress to the browser instead.

Defaults (`TrainOptions.Default`): seed 42, 6,000 steps, learning rate 0.01, batch 16, clip norm 1.0, any-start fraction 0.8.

## 5. Backpropagation

### 5.1 The principle

The forward pass is a chain of simple operations. The loss depends on the logits, the logits on the final LayerNorm, that on the residual stream, and so on back to the embeddings. The **chain rule** says the gradient of the loss with respect to something early is the product of the local derivatives along the way. Backpropagation walks the chain in reverse, carrying one quantity:

> <span style="color:orange;font-weight:600">`dX`</span> means "how much does the loss change per unit change in X".

At each operation we receive `d(output)` from the layer above and compute two things:

- `d(input)` to pass further back, and
- `d(parameter)` for any weights the operation owns.

For a matrix product `Y = A · W` the two rules are the ones you will see all through `Backward.cs`:

<span style="color:yellow;font-weight:600;font-size:18px">dA = dY · Wᵀ</span> (pass back)\
<span style="color:yellow;font-weight:600;font-size:18px">dW = Aᵀ · dY</span> (the <span style="color:green;font-weight:600">parameter</span> gradient)

### 5.2 Why it reads the trace

`Backward.cs` does <span style="color:red;font-weight:600">not</span> have its own forward pass. It calls the real `Transformer.Forward` in <span style="color:orange;font-weight:600">trace mode</span> and reads the recorded intermediate values (`probabilities`, `ln_f`, `block0.ffn.act`, `block0.attn.head0.weights`, and so on). The backward formulas need exactly those activations. This keeps `Llm.Core` the single source of truth for the model math. The only thing recomputed is the LayerNorm mean and inverse standard deviation, which the trace does not store.

### 5.3 The walk, step by step

The forward pass order is: embeddings, LN1, attention, residual, LN2, feed-forward, residual, final LN, tied output projection, softmax. `BackwardWindow` visits them in the reverse order. Here `t` is the number of positions and `N` the total predictions in the batch.

**1. Softmax and cross-entropy (fused)**

<span style="color:yellow;font-weight:600;font-size:18px">dLogits = (p − onehot(target)) / N</span>

This is the famous simple form. For each position, the gradient on every logit is its predicted probability, except the correct character's logit, which gets that probability minus 1. Wrong characters are pushed down in proportion to how much probability they stole; the right one is pushed up. The `/ N` is there because the loss is a mean.

**2. Output projection with tied embeddings**

The forward pass computes `logits = ln_f · Eᵀ` where `E` is the token embedding table (`tok_emb`). So

```
dLnF       = dLogits · E
dE (part 1) = dLogitsᵀ · ln_f
```

Because the input and output embeddings are <span style="color:red;font-weight:600">tied</span> (one matrix, used twice), <span style="color:green;font-weight:600">`E` (`tok_emb`)</span> collects gradient from two places. This is the first of two contributions; the second comes from the input side in step 8.

**3. Final LayerNorm**

`LayerNormBackward` adds to `ln_f.gain` and `ln_f.bias` and returns the gradient with respect to its input, `dResid2`. For `y = gain * xhat + bias` with `xhat = (x - mean) * inv`:

```
dGain = Σ dy · xhat
dBias = Σ dy
dx    = inv * ( dxhat - mean(dxhat) - xhat * mean(dxhat * xhat) )      where dxhat = dy * gain
```

The extra two terms in `dx` exist because the mean and variance of the row depend on every element of that row.

**4. Feed-forward sub-layer** (`resid2 = resid1 + ffnOut`)

A residual connection has a simple backward rule: <span style="color:red;font-weight:600">the gradient flows unchanged to *both* branches</span>. So `dResid1` starts as a copy of `dResid2`, and the feed-forward branch adds its own contribution on top.

```
dB2   = column sums of dResid2
dW2   = actᵀ · dResid2
dAct  = dResid2 · W2ᵀ
dPre  = GELU'(pre) * dAct           (elementwise, GeluBackward)
dB1   = column sums of dPre
dW1   = ln2ᵀ · dPre
dLn2  = dPre · W1ᵀ
dResid1 += LayerNormBackward(resid1, ln2 gain/bias, dLn2)
```

`GeluBackward` is the derivative of the tanh approximation of GELU used in the forward pass.

**5. Attention output projection** (`resid1 = x + attnOut`)

Again the residual copies the gradient: `dX` starts as a copy of `dResid1`.

```
dWo     = concatᵀ · dResid1
dConcat = dResid1 · Woᵀ
```

**6. Each attention head** (loop over 2 heads, 4 columns each)

Take the slice of `dConcat` that belongs to this head, `dOut`. The forward pass was `out = weights · V`, so

```
dWeights = dOut · Vᵀ
dV       = weightsᵀ · dOut
```

Then **softmax backward**, row by row:

```
dScores[i][j] = weights[i][j] * ( dWeights[i][j] - Σ_k dWeights[i][k] * weights[i][k] ) * (1/√headSize)
```

Two details matter here. The sum runs only over <span style="color:orange;font-weight:600">`j <= i`</span>: future positions were masked in the forward pass, got probability 0, and therefore <span style="color:red;font-weight:600">receive no gradient</span>. And the <span style="color:orange;font-weight:600">`1/√headSize`</span> factor is the same scaling the forward pass applied to the scores.

The scores were `Q · Kᵀ`, so

```
dQ = dScores · K
dK = dScoresᵀ · Q
```

The per-head results are written back into the matching columns of the full `dQ`, `dK`, `dV` matrices.

**7. Q, K, V projections and LN1**

All three projections read the same input `ln1`:

```
dWq = ln1ᵀ · dQ        dWk = ln1ᵀ · dK        dWv = ln1ᵀ · dV
dLn1 = dQ · Wqᵀ + dK · Wkᵀ + dV · Wvᵀ        (the three paths add up)
dX  += LayerNormBackward(embedding_sum, ln1 gain/bias, dLn1)
```

<span style="color:red;font-weight:600">Whenever one value feeds several consumers, the gradients from all consumers are summed.</span> That is the rule behind both the residual copies and this three-way sum.

**8. Embeddings**

The input was `x = tok_emb[token] + pos_emb[position]`. A lookup has a scatter-add as its backward:

```
dTokEmb[token at i]  += dX[i]     (for every position i)
dPosEmb[i]           += dX[i]
```

If the same character appears several times in the window, its row of `tok_emb` receives the sum. This is the second contribution to `tok_emb` (see step 2).

### 5.4 Accumulation over the batch

`LossAndGradients` runs the steps above for each of the 16 windows and **adds** into one `ModelGradients` object (`ModelGradients` has exactly one tensor per parameter, with the same names and shapes as `ParameterSpec`). Since `dLogits` was already divided by `N`, the sum over the batch is the gradient of the *mean* loss.

### 5.5 What the result looks like

After the walk, there is one number for each of the <span style="color:green;font-weight:600">1,004 parameters</span>. <span style="color:orange;font-weight:600">Large magnitude</span> means the loss is very sensitive to that weight right now. <span style="color:orange;font-weight:600">Sign</span> tells the direction: a positive gradient means "increasing this weight increases the loss", so the update should decrease it.

## 6. Gradient clipping and Adam

### Clipping

`ModelGradients.ClipGlobalNorm(1.0)` computes the length of the whole gradient as a single vector: <span style="color:yellow;font-weight:600">norm = √(Σ g²)</span> over all 1,004 values. If it is longer than <span style="color:orange;font-weight:600">1</span>, every gradient is multiplied by <span style="color:yellow;font-weight:600">1 / norm</span>. <span style="color:red;font-weight:600">The direction is unchanged, only the step length is capped.</span> This stops one unlucky batch from throwing the weights far away. A norm that is NaN or infinity is not scaled; the loop has already thrown by then.

### Adam

Plain gradient descent would do `w -= lr * g`. Adam (`Adam.cs`) keeps two running averages per <span style="color:green;font-weight:600">parameter</span>:

```
m = 0.9   * m + 0.1   * g        (momentum: smoothed direction)
v = 0.999 * v + 0.001 * g²       (smoothed squared gradient: typical size)

m̂ = m / (1 - 0.9^step)           (bias correction: m and v start at 0,
v̂ = v / (1 - 0.999^step)          so early values would be too small)
```

<span style="color:yellow;font-weight:600;font-size:18px">w −= lr × m̂ / ( √v̂ + 1e-8 )</span>

Dividing by <span style="color:orange;font-weight:600">`√v̂`</span> gives every parameter its own step size: weights with consistently large gradients take careful steps, weights with tiny gradients are boosted. This matters in this model because the parameters differ a lot in sensitivity (LayerNorm gains versus attention weights versus embeddings). The learning rate is 0.01.

## 7. Proving the gradients are right

Backprop written by hand is easy to get subtly wrong, and <span style="color:red;font-weight:600">a wrong gradient still "trains", just badly and silently</span>. So there is a mandatory check, `src/llm/tests/Llm.Tests/Training/GradientCheckTests.cs`, with one test per parameter tensor.

For a parameter `w`, the **central finite difference** estimates the same derivative without calculus:

<span style="color:yellow;font-weight:600;font-size:18px">numeric = ( loss(w + ε) − loss(w − ε) ) / (2ε)</span>

The test compares it with the analytic gradient from `Backward`:

<span style="color:yellow;font-weight:600;font-size:18px">relative error = |analytic − numeric| / max(1e-8, |analytic| + |numeric|)</span>, which <span style="color:red;font-weight:600">must be &lt; 1e-2</span>

Practical details from the code:

- The loss used for the check, `Backward.Loss`, is computed in `double` so rounding does not swamp the difference.
- The step is <span style="color:orange;font-weight:600">`ε = 1e-2`</span> rather than 1e-3, because the model runs in `float` and a smaller step makes the float noise dominate.
- Differences below `1e-5` pass regardless of relative error (below the numeric noise).
- Tensors under 64 values are checked in full. Larger ones check the first, the last and 20 seeded random elements.
- At least one checked element per tensor must have a gradient above `1e-4`, otherwise the test fails, so a tensor cannot pass by being all zeros.
- A separate test requires every tensor to have a non-zero gradient somewhere.

Run with `dotnet test` in `src/llm/`.

## 8. Reproducing the committed weights

From the repository root (about 15 seconds):

```
dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt
dotnet run --project src/llm/tiny/Llm.Trainer -- train --seed 42 --out data/weights.json
```

The second command is the same as

```
train --seed 42 --steps 6000 --lr 0.01 --batch 16 --clip 1 --any-start 0.8 --corpus data/corpus.txt --out data/weights.json
```

Result of the committed run:

| | Loss (nats per character) |
|---|---|
| Uniform guess (`ln 28`) | <span style="color:red;font-weight:600">3.332</span> |
| Training sentences | <span style="color:green;font-weight:600">0.3956</span> |
| Validation sentences | <span style="color:green;font-weight:600">0.4373</span> |

Sample (prompt `the `, temperature 0.7, top-k 5, seed 42): `the owl ate home. the cat ran home. the cat`

<span style="color:orange;font-weight:600">The same command gives the same bytes on the same platform.</span> `MathF.Exp` and `MathF.Tanh` can differ in the last bit across operating systems or CPUs, so another machine should reach the same losses to about three digits, not necessarily the same file.

<span style="color:red;font-weight:600">`init-weights` writes untrained random weights without any training. They produce gibberish, and the app's "trained on a toy grammar" notes are wrong while they are in `data/weights.json`.</span>

## 9. Live training in the app

The same `TrainingLoop` that the CLI uses also runs behind the SignalR hub `/hubs/training` (`TrainingHub`, `TrainingSession`). The browser calls `Train(request)` and receives a stream of events:

| Event | When | Content |
|---|---|---|
| `started` | once | total steps, parameter count, number of training and validation sentences, uniform loss |
| `progress` | step 0, every `reportEvery` steps, last step | step, batch loss, training loss, validation loss, a 40-character sample generated from the current weights, and all tensors |
| `completed` | once | final step and losses |

What this means:

- The loop calls its progress callback; the session converts that into events. The Training screen draws the **loss curve** from them, the **parameter map** from the streamed tensors (you can watch the random cells settle), and the **samples** (gibberish at step 0, words and then grammar later).
- The run happens on a <span style="color:orange;font-weight:600">private copy</span> of the weights. <span style="color:red;font-weight:600">The loaded model and `data/weights.json` never change.</span>
- Only <span style="color:orange;font-weight:600">one run at a time</span>, process-wide. Stopping the stream or disconnecting cancels the run within one step (the loop checks the cancellation token at the start of every step).
- Errors arrive as `HubException`: invalid input names the field, a missing corpus says to run `make-corpus`, divergence names the step.
- Run it against a **Release** build of the API. Debug is about ten times slower (about 21 s in Release).

With the default settings the app reproduces the CLI run: training loss 0.3956 and validation loss 0.4373.

## 10. Reading the numbers

A rough guide to what you see in the Training screen:

- **Step 0, loss about <span style="color:red;font-weight:600">3.3</span>.** Random weights give nearly uniform probabilities, so the loss is near `ln 28`.
- **Early steps, a fast drop.** The model first learns easy statistics: spaces and periods, which letters are common.
- **Plateau, then another drop.** Word spellings (`cat`, `ran`) and then the sentence structure (determiner, noun, verb, optional place, period).
- **End, about <span style="color:green;font-weight:600">0.4</span>.** What is left is the real randomness of the grammar (which noun, which verb, which ending).
- **Training loss below validation loss.** A small gap (0.396 versus 0.437) is normal and means the model fits seen sentences slightly better than unseen ones. With only 216 training sentences and 1,004 parameters, <span style="color:red;font-weight:600">a large gap would be a sign of memorizing</span>.
- **Batch loss is noisy.** It is the loss of just 16 windows and jumps around, which is why the training and validation losses are computed on the full sets.
- **<span style="color:red;font-weight:600">`NaN` or divergence.</span>** The run stops with an error naming the step. Typical cause: a learning rate that is too high.
