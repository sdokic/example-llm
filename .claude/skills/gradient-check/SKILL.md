---
name: gradient-check
description: Verify hand-written backpropagation in Llm.Core/Llm.Trainer with finite-difference gradient checks. Use whenever training code, a loss function, or any layer's backward pass is added or changed (phase 5).
---

# Gradient check

Hand-written backprop is the riskiest part of the project. No training result is trusted until every parameter tensor passes this check.

## Method
For each named parameter tensor, on a small fixed batch (2 to 3 short prompts):
1. Compute analytic gradients with the backward pass.
2. For a sample of elements (all of them for tensors under 64 values, otherwise about 20 random plus the first and last), compute the numeric gradient:
   `(loss(w + e) - loss(w - e)) / (2 e)` with e around 1e-3 in float, or use `double` for the check build.
3. Compare with relative error `|a - n| / max(1e-8, |a| + |n|)`. Pass at under about 1e-2 in float (1e-5 in double).

## Steps
1. Write the check as an xUnit test in `tests/Llm.Tests/Training/` with a fixed seed.
2. Run it per tensor so a failure names the tensor (token embedding, positional, Wq, Wk, Wv, Wo, W1, b1, W2, b2, each LayerNorm).
3. On failure, bisect by layer: check the loss on logits alone, then add softmax, feed-forward, attention, LayerNorm in order.
4. After it passes, run a sanity training run: loss on a tiny repeated sentence must fall toward 0 within a few hundred steps.

## Common bugs
- Missing gradient from the tied embedding's output use (it must sum with the input-embedding gradient).
- Causal mask positions receiving gradient.
- Softmax and cross-entropy not fused, causing instability.
- LayerNorm backward missing the mean and variance terms.
- Gradients accumulated across steps without zeroing.

## Rules
- Do not change tolerances to force a pass; report the failing tensor and error instead.
- Training results shipped as `weights.json` need a documented, reproducible command and seed.
