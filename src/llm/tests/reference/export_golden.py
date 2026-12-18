"""Reference forward pass for the golden tests. Pure Python, no packages needed.

This is an independent implementation of the model in float64, written from the architecture spec and not from the C# code.
It creates seeded weights, runs a few prompts and writes everything (weights and every traced tensor) to
tests/Llm.Tests/Golden/forward-golden.json. The C# test loads that file, runs the C# forward pass on the same weights
and compares every tensor.

Run from the repository root:
    python tests/reference/export_golden.py

Weights are seeded with SplitMix64 + Box-Muller (std 0.2) and rounded to float32, so the file is reproducible.
LayerNorm gains are 1, biases are 0. These weights are NOT trained.
"""

import json
import math
import struct
import sys
from pathlib import Path

MASK = (1 << 64) - 1
VOCAB = "abcdefghijklmnopqrstuvwxyz ."
V, D, C, HEADS, F = 28, 8, 16, 2, 20
HS = D // HEADS
SEED = 42
STD = 0.2
EPS = 1e-5
MASKED = -1e9


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & MASK

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def next_double(self):
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def next_gaussian(self):
        u1 = 1.0 - self.next_double()
        u2 = self.next_double()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def param_shapes():
    return [
        ("tok_emb", [V, D]),
        ("pos_emb", [C, D]),
        ("block0.ln1.gain", [D]),
        ("block0.ln1.bias", [D]),
        ("block0.attn.wq", [D, D]),
        ("block0.attn.wk", [D, D]),
        ("block0.attn.wv", [D, D]),
        ("block0.attn.wo", [D, D]),
        ("block0.ln2.gain", [D]),
        ("block0.ln2.bias", [D]),
        ("block0.ffn.w1", [D, F]),
        ("block0.ffn.b1", [F]),
        ("block0.ffn.w2", [F, D]),
        ("block0.ffn.b2", [D]),
        ("ln_f.gain", [D]),
        ("ln_f.bias", [D]),
    ]


def make_weights():
    rng = SplitMix64(SEED)
    weights = {}
    for name, shape in param_shapes():
        n = 1
        for s in shape:
            n *= s
        if name.endswith(".gain"):
            data = [1.0] * n
        elif ".bias" in name or name in ("block0.ffn.b1", "block0.ffn.b2"):
            data = [0.0] * n
        else:
            data = [f32(rng.next_gaussian() * STD) for _ in range(n)]
        weights[name] = {"shape": shape, "data": data}
    return weights


def mat(w):
    """Weight tensor (flat) as a list of rows."""
    rows, cols = w["shape"]
    return [w["data"][r * cols:(r + 1) * cols] for r in range(rows)]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def transpose(a):
    return [list(r) for r in zip(*a)]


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


def softmax_rows(x):
    out = []
    for row in x:
        m = max(row)
        e = [math.exp(v - m) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out


def pack(m):
    """A 2D list as a named-tensor payload."""
    return {"shape": [len(m), len(m[0])], "data": [v for row in m for v in row]}


def forward(weights, tokens):
    w = weights
    t = len(tokens)
    trace = {}
    tok_table, pos_table = mat(w["tok_emb"]), mat(w["pos_emb"])
    tok_emb = [tok_table[i] for i in tokens]
    pos_emb = [pos_table[i] for i in range(t)]
    x = add(tok_emb, pos_emb)
    trace["tok_embedding"], trace["pos_embedding"], trace["embedding_sum"] = pack(tok_emb), pack(pos_emb), pack(x)

    ln1 = layer_norm(x, w["block0.ln1.gain"]["data"], w["block0.ln1.bias"]["data"])
    trace["block0.ln1"] = pack(ln1)
    q = matmul(ln1, mat(w["block0.attn.wq"]))
    k = matmul(ln1, mat(w["block0.attn.wk"]))
    v = matmul(ln1, mat(w["block0.attn.wv"]))
    trace["block0.attn.q"], trace["block0.attn.k"], trace["block0.attn.v"] = pack(q), pack(k), pack(v)

    head_outputs = []
    for h in range(HEADS):
        sl = slice(h * HS, (h + 1) * HS)
        qh = [r[sl] for r in q]
        kh = [r[sl] for r in k]
        vh = [r[sl] for r in v]
        scores = [[s / math.sqrt(HS) for s in row] for row in matmul(qh, transpose(kh))]
        masked = [[s if j <= i else MASKED for j, s in enumerate(row)] for i, row in enumerate(scores)]
        weights_h = softmax_rows(masked)
        out = matmul(weights_h, vh)
        p = f"block0.attn.head{h}."
        for name, val in [("q", qh), ("k", kh), ("v", vh), ("scores", scores), ("masked_scores", masked),
                          ("weights", weights_h), ("output", out)]:
            trace[p + name] = pack(val)
        head_outputs.append(out)

    concat = [sum((head_outputs[h][i] for h in range(HEADS)), []) for i in range(t)]
    attn_out = matmul(concat, mat(w["block0.attn.wo"]))
    resid1 = add(x, attn_out)
    trace["block0.attn.concat"], trace["block0.attn.out"], trace["block0.resid1"] = pack(concat), pack(attn_out), pack(resid1)

    ln2 = layer_norm(resid1, w["block0.ln2.gain"]["data"], w["block0.ln2.bias"]["data"])
    pre = add_bias(matmul(ln2, mat(w["block0.ffn.w1"])), w["block0.ffn.b1"]["data"])
    act = gelu(pre)
    ffn_out = add_bias(matmul(act, mat(w["block0.ffn.w2"])), w["block0.ffn.b2"]["data"])
    resid2 = add(resid1, ffn_out)
    for name, val in [("block0.ln2", ln2), ("block0.ffn.pre", pre), ("block0.ffn.act", act),
                      ("block0.ffn.out", ffn_out), ("block0.resid2", resid2)]:
        trace[name] = pack(val)

    ln_f = layer_norm(resid2, w["ln_f.gain"]["data"], w["ln_f.bias"]["data"])
    logits = matmul(ln_f, transpose(tok_table))  # tied embeddings
    trace["ln_f"], trace["logits"], trace["probabilities"] = pack(ln_f), pack(logits), pack(softmax_rows(logits))
    return trace


def main():
    prompts = [
        ("short", "hi"),
        ("repeated tokens", "aaaa aaaa"),
        ("full context", "the cat sat. the"),
    ]
    weights = make_weights()
    cases = []
    for name, text in prompts:
        tokens = [VOCAB.index(c) for c in text]
        cases.append({"name": name, "text": text, "tokens": tokens, "tensors": forward(weights, tokens)})
    golden = {
        "generator": "tests/reference/export_golden.py (pure Python, float64, python " + sys.version.split()[0] + ")",
        "note": "Seeded random weights, not trained. Do not edit by hand; regenerate with the generator.",
        "config": {"vocabSize": V, "dModel": D, "contextLength": C, "heads": HEADS, "feedForward": F},
        "weights": weights,
        "cases": cases,
    }
    out = Path(__file__).resolve().parents[1] / "Llm.Tests" / "Golden" / "forward-golden.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=None, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
