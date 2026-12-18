---
name: golden-tests
description: Create or update golden-vector tests that compare the C# forward pass with PyTorch reference outputs. Use when the model math, weights, tokenizer or config changes, or when a numeric mismatch needs debugging.
---

# Golden tests

The C# forward pass in `Llm.Core` must match a PyTorch reference to a tolerance of about 1e-5 (float).

## What a golden file contains
- Config (V, d, C, heads, f) and the weights used, by stable tensor name.
- A few fixed prompts (include the empty-ish short prompt, a full-context prompt, and one with repeated tokens).
- For each prompt: token ids and every traced intermediate (embeddings + position, post-LayerNorm, Q/K/V per head, attention weights, attention output, feed-forward output, final logits, softmax probabilities).

Store under `tests/Llm.Tests/Golden/`. Record the PyTorch version and the command that produced the file in a header or sibling `README`.

## Steps
1. Generate or refresh the reference output from the PyTorch script (documented, seeded, reproducible).
2. Write or update an xUnit test that loads the golden file, runs the traced forward pass, and asserts each tensor within tolerance. Report the first tensor that fails, not just the final logits.
3. Run `dotnet test`. If a test fails, locate the earliest diverging stage (embedding, LayerNorm, attention, feed-forward, logits) before changing any code.

## Common causes of mismatch
- LayerNorm epsilon or biased vs unbiased variance.
- Attention scaling (divide by sqrt of head size, not d_model) and causal mask applied before softmax.
- Weight layout (row vs column major, transposes in Q/K/V/O).
- Tied embedding used transposed for the output projection.
- GELU vs ReLU, exact vs tanh approximation.

## Rules
- Never loosen the tolerance to make a test pass without telling the user why.
- Never hand-edit golden numbers.
