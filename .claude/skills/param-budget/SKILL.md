---
name: param-budget
description: Compute and verify the parameter count of the tiny transformer. Use whenever the model config changes (vocab, d_model, context, heads, feed-forward size, layers), when asked about the "1,000 parameters" budget, or before exporting weights.
---

# Parameter budget

The model must stay close to 1,000 parameters, and the count must always be computed from the config, never hardcoded.

## Formula (1 block, pre-LayerNorm, tied embeddings, learned positions)
| Tensor | Count |
|---|---|
| Token embedding (shared with output) | V x d |
| Positional embedding | C x d |
| Attention Wq, Wk, Wv, Wo (no bias) | 4 x d x d |
| Feed-forward W1 + b1 + W2 + b2 | d x f + f + f x d + d |
| LayerNorm (gain + bias) x 3 (pre-attn, pre-ffn, final) | 3 x 2 x d |

V = vocab, d = d_model, C = context length, f = feed-forward width.
Heads split d; they do not add parameters while Wq/Wk/Wv/Wo stay d x d.

Reference config (V=28, d=8, C=16, f=16): 224 + 128 + 256 + 280 + 48 = 936.

## Steps
1. Read the proposed config.
2. Compute each row above and the total. Show the table.
3. Check the total against the target (about 1,000, within roughly 5%). If outside, suggest the smallest change that fixes it (for example f 16 -> 18 adds 34 parameters at d=8; always recompute rather than estimate).
4. Confirm the code's reported per-tensor counts (`GET /api/model` once it exists) match this table exactly.
5. If the config changed, flag that existing `weights.json` and golden vectors are now invalid and must be regenerated.

## Rules
- Do not edit CLAUDE.md's spec numbers without telling the user the new total.
- d must be divisible by the number of heads.
