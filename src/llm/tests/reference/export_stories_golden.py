"""Reference forward pass of the stories model for the golden tests. Pure Python, no packages needed.

This is an independent implementation in float64, written from the architecture spec and not from the C# code (the
existing export_golden.py works the same way; PyTorch is not needed). It builds weights from a documented formula, runs two
fixed token sequences and writes logits and probabilities to
src/llm/tests/Llm.Stories.Tests/Golden/stories-forward-golden.json. The C# test builds the same weights, runs the C#
forward pass and compares within 1e-5. The JSON is checked in, so the tests run without Python.

Run from the repository root:
    python src/llm/tests/reference/export_stories_golden.py

Weights (not trained): for the tensor at position k in file order, w[i] = 0.1 * sin(0.37 * i + k), rounded to float32;
LayerNorm gains are 1 + that value. Biases use the formula too (not zero), so every parameter changes the output.
File order: tok_emb, pos_emb, then per block ln1.gain ln1.bias attn.wq attn.wk attn.wv attn.wo ln2.gain ln2.bias
ffn.w1 ffn.b1 ffn.w2 ffn.b2, then ln_f.gain, ln_f.bias. The output layer reuses tok_emb (tied).
"""

import json
import math
import struct
from pathlib import Path

BLOCKS, D, HEADS, FF, CONTEXT, VOCAB = 2, 8, 2, 16, 6, 40
HS = D // HEADS
EPS = 1e-5
MASKED = -1e9
SEQUENCES = [[3, 17, 5, 39, 0, 22], [1, 2, 3, 38]]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def tensor_shapes():
    shapes = [("tok_emb", [VOCAB, D]), ("pos_emb", [CONTEXT, D])]
    for b in range(BLOCKS):
        p = f"block{b}."
        shapes += [
            (p + "ln1.gain", [D]), (p + "ln1.bias", [D]),
            (p + "attn.wq", [D, D]), (p + "attn.wk", [D, D]), (p + "attn.wv", [D, D]), (p + "attn.wo", [D, D]),
            (p + "ln2.gain", [D]), (p + "ln2.bias", [D]),
            (p + "ffn.w1", [D, FF]), (p + "ffn.b1", [FF]), (p + "ffn.w2", [FF, D]), (p + "ffn.b2", [D]),
        ]
    shapes += [("ln_f.gain", [D]), ("ln_f.bias", [D])]
    return shapes


def make_weights():
    weights = {}
    for k, (name, shape) in enumerate(tensor_shapes()):
        n = 1
        for s in shape:
            n *= s
        data = []
        for i in range(n):
            w = 0.1 * math.sin(0.37 * i + k)
            data.append(f32(1.0 + w) if name.endswith(".gain") else f32(w))
        weights[name] = {"shape": shape, "data": data}
    return weights


def mat(w):
    rows, cols = w["shape"]
    return [w["data"][r * cols:(r + 1) * cols] for r in range(rows)]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def add_bias(a, bias):
    return [[x + b for x, b in zip(row, bias)] for row in a]


def layer_norm(x, gain, bias):
    out = []
    for row in x:
        mean = sum(row) / len(row)
        var = sum((v - mean) ** 2 for v in row) / len(row)
        inv = 1.0 / math.sqrt(var + EPS)
        out.append([(v - mean) * inv * g + b for v, g, b in zip(row, gain, bias)])
    return out


def gelu(x):
    c = math.sqrt(2.0 / math.pi)
    return [[0.5 * v * (1.0 + math.tanh(c * (v + 0.044715 * v ** 3))) for v in row] for row in x]


def softmax(row):
    m = max(row)
    e = [math.exp(v - m) for v in row]
    s = sum(e)
    return [v / s for v in e]


def forward(weights, tokens):
    t = len(tokens)
    tok, pos = mat(weights["tok_emb"]), mat(weights["pos_emb"])
    x = [[tok[tokens[i]][j] + pos[i][j] for j in range(D)] for i in range(t)]

    for b in range(BLOCKS):
        p = f"block{b}."
        h = layer_norm(x, weights[p + "ln1.gain"]["data"], weights[p + "ln1.bias"]["data"])
        q = matmul(h, mat(weights[p + "attn.wq"]))
        k = matmul(h, mat(weights[p + "attn.wk"]))
        v = matmul(h, mat(weights[p + "attn.wv"]))
        ctx = [[0.0] * D for _ in range(t)]
        for head in range(HEADS):
            lo = head * HS
            for i in range(t):
                scores = []
                for j in range(t):
                    dot = sum(q[i][lo + e] * k[j][lo + e] for e in range(HS))
                    scores.append(MASKED if j > i else dot / math.sqrt(HS))
                probs = softmax(scores)
                for j in range(t):
                    for e in range(HS):
                        ctx[i][lo + e] += probs[j] * v[j][lo + e]
        mid = add(x, matmul(ctx, mat(weights[p + "attn.wo"])))
        h2 = layer_norm(mid, weights[p + "ln2.gain"]["data"], weights[p + "ln2.bias"]["data"])
        act = gelu(add_bias(matmul(h2, mat(weights[p + "ffn.w1"])), weights[p + "ffn.b1"]["data"]))
        x = add(mid, add_bias(matmul(act, mat(weights[p + "ffn.w2"])), weights[p + "ffn.b2"]["data"]))

    final = layer_norm(x, weights["ln_f.gain"]["data"], weights["ln_f.bias"]["data"])
    logits = [[sum(final[i][j] * tok[vi][j] for j in range(D)) for vi in range(VOCAB)] for i in range(t)]
    return logits, [softmax(row) for row in logits]


def main():
    weights = make_weights()
    cases = []
    for tokens in SEQUENCES:
        logits, probs = forward(weights, tokens)
        cases.append({"tokens": tokens, "logits": logits, "probabilities": probs})

    out = {
        "generator": "src/llm/tests/reference/export_stories_golden.py (pure Python, float64)",
        "note": "Formula weights, not trained. Do not edit by hand; regenerate with the generator.",
        "weightFormula": "w[i] = 0.1 * sin(0.37 * i + k), k = tensor position in file order, rounded to float32; ln gains are 1 + w",
        "config": {"blocks": BLOCKS, "dModel": D, "heads": HEADS, "feedForward": FF, "context": CONTEXT, "vocab": VOCAB},
        "cases": cases,
    }
    target = Path(__file__).resolve().parents[1] / "Llm.Stories.Tests" / "Golden" / "stories-forward-golden.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
