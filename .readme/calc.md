# Forward pass: Tokenize and Embed

Input: `the ` (4 characters: `t`, `h`, `e`, space)

> All numbers below are illustrative. In a real model, `tok_emb` and `pos_emb` are learned during training.

---

## Step 1: Tokenize

Each character becomes an id from 0 to 27. Assumed mapping: space = 0, a = 1, b = 2, … z = 26, 27 = extra.

| char | t | h | e | ␣ |
|---|---|---|---|---|
| **id** | 20 | 8 | 5 | 0 |
| **position** | 0 | 1 | 2 | 3 |

---

## Step 2: Embed

Two lookup tables: ❌ Negative

- `tok_emb` has 28 rows (one per character), each with 8 numbers. This is **what** the character is.
- `pos_emb` has one row per position, each with 8 numbers. This is **where** the character is.

For each character, look up its `tok_emb` row and its `pos_emb` row, then add them column by column.

### <span style="color:green;font-weight:600">tok_emb (28 × 8)</span> ✅

| id | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
|<span style="color:orange;font-weight:600">0</span>| **␣** | -0.1 | 0.2 | 0.0 | -0.3 | 0.1 | 0.4 | -0.2 | 0.3 |
| 1 | a | 0.5 | -0.1 | 0.3 | 0.2 | -0.4 | 0.1 | 0.0 | -0.2 |
| 2 | b | -0.3 | 0.4 | -0.1 | 0.0 | 0.2 | -0.5 | 0.3 | 0.1 |
| … | … | … | … | … | … | … | … | … | … |
| <span style="color:orange;font-weight:600">5</span> | **e** | 0.4 | 0.1 | -0.3 | 0.6 | 0.0 | -0.2 | 0.1 | 0.5 |
| … | … | … | … | … | … | … | … | … | … |
| <span style="color:orange;font-weight:600">8</span> | **h** | 0.2 | -0.5 | 0.1 | 0.9 | -0.3 | 0.0 | 0.4 | -0.1 |
| … | … | … | … | … | … | … | … | … | … |
| <span style="color:orange;font-weight:600">20</span> | **t** | -0.2 | 0.3 | 0.7 | -0.1 | 0.2 | 0.1 | -0.4 | 0.0 |
| … | … | … | … | … | … | … | … | … | … |
| 26 | z | 0.1 | 0.0 | -0.2 | 0.3 | -0.1 | 0.6 | 0.2 | -0.3 |
| 27 | (extra) | 0.0 | -0.3 | 0.4 | -0.2 | 0.5 | 0.0 | -0.1 | 0.2 |

### <span style="color:green;font-weight:600">pos_emb (positions × 8)</span>

| pos | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| **0** | 0.3 | 0.0 | -0.1 | 0.2 | -0.2 | 0.1 | 0.0 | 0.4 |
| **1** | 0.1 | 0.3 | -0.2 | 0.0 | 0.5 | -0.4 | 0.1 | 0.2 |
| **2** | -0.2 | 0.1 | 0.3 | -0.1 | 0.0 | 0.2 | -0.3 | 0.1 |
| **3** | 0.0 | -0.2 | 0.1 | 0.4 | -0.1 | 0.0 | 0.2 | -0.3 |
| … | … | … | … | … | … | … | … | … |

---

## Worked example: <span style="color:green;font-weight:600">h (id 8)</span> at position 1

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| <span style="color:green;font-weight:600">tok_emb[8]</span> | 0.2 | -0.5 | 0.1 | 0.9 | -0.3 | 0.0 | 0.4 | -0.1 |
| <span style="color:green;font-weight:600">pos_emb[1]</span> | 0.1 | 0.3 | -0.2 | 0.0 | 0.5 | -0.4 | 0.1 | 0.2 |
| <span style="color:yellow;font-weight:600">sum</span> | **0.3** | **-0.2** | **-0.1** | **0.9** | **0.2** | **-0.4** | **0.5** | **0.1** |

## Worked example: <span style="color:green;font-weight:600">a (id 1)</span>  at position 1

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| <span style="color:green;font-weight:600">tok_emb[1]</span> | 0.5 | -0.1 | 0.3 | 0.2 | -0.4 | 0.1 | 0.0 | -0.2 |
| <span style="color:green;font-weight:600">pos_emb[1]</span> | 0.1 | 0.3 | -0.2 | 0.0 | 0.5 | -0.4 | 0.1 | 0.2 |
| <span style="color:yellow;font-weight:600">sum</span> | **0.6** | **0.2** | **0.1** | **0.2** | **0.1** | **-0.3** | **0.1** | **0.0** |

Each column is added on its own. For example, d0 = 0.5 + 0.1 = 0.6 and d5 = 0.1 + (-0.4) = -0.3.

---

## Result: the 4 × 8 table for `the `

| row | char | from | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | t | `tok_emb[20] + pos_emb[0]` | 0.1 | 0.3 | 0.6 | 0.1 | 0.0 | 0.2 | -0.4 | 0.4 |
| 1 | h | `tok_emb[8] + pos_emb[1]` | 0.3 | -0.2 | -0.1 | 0.9 | 0.2 | -0.4 | 0.5 | 0.1 |
| 2 | e | `tok_emb[5] + pos_emb[2]` | 0.2 | 0.2 | 0.0 | 0.5 | 0.0 | 0.0 | -0.2 | 0.6 |
| 3 | ␣ | `tok_emb[0] + pos_emb[3]` | -0.1 | 0.0 | 0.1 | 0.1 | 0.0 | 0.4 | 0.0 | 0.0 |

---

## Why add the position?

Without `pos_emb`, an `h` would get the same vector wherever it appears, and the model couldn't tell `the` from `eht`.

Adding the position row gives the same character a slightly different vector at each position, so each row carries both **what** the character is and **where** it is.

## What the trace shows per character

1. The character and its id
2. The `tok_emb` row that was looked up
3. The `pos_emb` row that was looked up
4. Their column-by-column sum, which is the row in the 4 × 8 table

---

# Step 3: LayerNorm (`ln1`)

Each vector is rescaled to mean 0 and variance 1, then multiplied by a learned gain and shifted by a learned bias. This keeps the numbers in a stable range.

LayerNorm works on **one row at a time**: each of the 4 vectors is normalized across its own 8 numbers.

## Normalization Formula
<span style="color:yellow;font-weight:600; font-size:18px">output = gain × (x − mean) / √(variance + ε) + bias</span>


## Worked example: row 1 (`h`)

```
x = [0.3, -0.2, -0.1, 0.9, 0.2, -0.4, 0.5, 0.1]
```

### A. Mean

(0.3 − 0.2 − 0.1 + 0.9 + 0.2 − 0.4 + 0.5 + 0.1) / 8 = 1.3 / 8 = **0.1625**

### B. Subtract the mean, then find the variance

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| x | 0.3 | -0.2 | -0.1 | 0.9 | 0.2 | -0.4 | 0.5 | 0.1 |
| x − mean | <span style="color:orange;font-weight:600">0.1375</span> | -0.3625 | -0.2625 | 0.7375 | 0.0375 | -0.5625 | 0.3375 | -0.0625 |
| (x − mean)² | 0.0189 | 0.1314 | 0.0689 | 0.5439 | 0.0014 | 0.3164 | 0.1139 | 0.0039 |

<span style="color:red;font-weight:600">Variance</span> = (0.0039 +  0.0189 + 0.1314 + 0.0689 + 0.5439 + 0.0014 + 0.3164 + 0.1139 + 0.0039) /8\
<span style="color:red;font-weight:600">Variance</span> = 1.1988 / 8 = **0.1498**.\
<span style="color:red;font-weight:600">Standard Deviation</span>  = √0.1498 ≈ **0.387**.


### C. Divide by the standard deviation

<span style="color:green;font-weight:600; font-size:20px;">ε</span> is a tiny number (e.g. 0.00001) that prevents division by zero. Here it doesn't change the result.\
If we follow <span style="color:yellow;font-weight:600">normalization formula</span>
we will have:

<span style="color:orange;font-weight:600">0.1375</span> / 0.387 + <span style="color:green;font-weight:600; font-size:20px;">ε</span> ≈ <span style="color:red;font-weight:600">0.36</span>

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| normalized | <span style="color:red;font-weight:600">0.36</span> | -0.94 | -0.68 | 1.91 | 0.10 | -1.45 | 0.87 | -0.16 |

This row now has mean 0 and variance 1.

### D. Multiply by the gain, then add the bias

`gain` and `bias` are learned parameters for `ln1`, with 8 numbers each, and the same ones are used for every row. The values below are illustrative. At the start of training, gain is all 1s and bias is all 0s.

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| normalized | 0.36 | -0.94 | -0.68 | 1.91 | 0.10 | -1.45 | 0.87 | -0.16 |
| × gain | 1.0 | 0.5 | 1.2 | 0.8 | 1.0 | 1.5 | 0.9 | 1.1 |
| + bias | 0.0 | 0.1 | -0.1 | 0.0 | 0.2 | 0.0 | -0.1 | 0.0 |
| **output** | **0.36** | **-0.37** | **-0.92** | **1.53** | **0.30** | **-2.18** | **0.68** | **-0.18** |

For example, d1 = −0.94 × 0.5 + 0.1 = −0.37.

The other three rows (`t`, `e`, space) go through the same steps, each with its own mean and variance. The result is still a 4 × 8 table.

## About LayerNorm

As vectors pass through many layers, their numbers can drift very large or very small, which makes training unstable. Normalizing puts every row back on the same scale. The gain and bias then let the model stretch or shift each dimension back if that turns out to help.


# Step 4: Attention

Each position builds three vectors from its normalized vector:
- <span style="color:orange;font-weight:600;">Q</span> query ("What am I looking for"),
- <span style="color:orange;font-weight:600">K</span> key ("What do I contain")
- <span style="color:orange;font-weight:600">V</span> value ("What information should I provide?")

Positions then use <span style="color:orange;font-weight:600;">Q</span> and <span style="color:orange;font-weight:600">K</span>  to decide how much to borrow from each earlier position's <span style="color:orange;font-weight:600">V</span>.

## EXAMPLE 1
<span style="color:gold;font-weight:600;font-size:16px">Q: "The server crashed because it ran out of memory."</span>

When predicting the meaning of **it**, the model should focus more on "server" than on other words. Attention assigns <span style="color:green;font-weight:600;">higher weight</span> to relevant tokens and <span style="color:red;font-weight:600;">lower weight</span> to less relevant ones.

If we take that one word is token, <span style="color:orange;font-weight:600">K</span> values would be 4 tokens:
- The
- server
- crashed
- because

It is obvious that 'The' should not have higher weight than 'server'.
## Attention is the mathematical version of that selective focus


```
Attention(Q,K,V) = softmax(QKᵀ / √d)V

QKᵀ  - measures similarity between tokens.
softmax - converts scores into probabilities.
V - supplies the actual information that gets combined.
```

The worked example follows **head 0** and **position 2 (`e`)**. <br>
<span style="color:red;font-weight:600; font-size:18px;">
All weights are illustrative:</span>
- Wk
- Wq
- Wv

Numbers are computed in code and rounded to 2–3 decimals, so recomputing by hand may differ by about ±0.01.

## Input
the `ln1` output (4 × 8)

Row 1 is the `h` row from Step 3. The other rows went through the same LayerNorm steps.
See how <span style="color:red;font-weight:600">0.36</span> has been calculated above.

This **INPUT** matrix will be used to calculate <span style="color:orange;font-weight:600;">Q</span>, <span style="color:orange;font-weight:600;">K</span> and <span style="color:orange;font-weight:600;">V</span>.

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.22 | 0.34 | 1.78 | -0.18 | -0.38 | 0.20 | -1.92 | 0.94 |
| 1 | h | <span style="color:red;font-weight:600">0.36</span>| -0.37 | -0.92 | 1.53 | 0.30 | -2.18 | 0.68 | -0.18 |
| 2 | e | 0.15 | 0.18 | -0.87 | 1.06 | -0.44 | -0.96 | -1.38 | 1.89 |
| 3 | ␣ | -1.15 | -0.12 | 0.22 | 0.22 | -0.24 | 3.60 | -0.50 | -0.48 |

## Weight matrices (8 × 8 each)

Each matrix row is an input dimension (d0–d7) and each column is an output dimension (c0–c7). To get output column `c`, dot the input row with column `c` of the matrix.

### `wq`

| `wq` row | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---|---|---|---|---|---|---|---|
| d0 | 0.5 | -0.5 | -0.5 | -0.25 | -0.5 | 0.5 | 0.5 | 0 |
| d1 | -0.5 | -0.5 | -0.25 | 0 | 0.25 | 0 | -0.25 | -0.5 |
| d2 | 0.25 | 0.25 | -0.5 | -0.5 | 0 | -0.25 | 0.5 | 0 |
| d3 | 0 | 0 | 0.25 | 0 | -0.5 | 0.25 | 0.25 | 0.5 |
| d4 | 0.25 | -0.25 | -0.25 | 0.25 | 0.25 | 0.25 | 0.5 | -0.25 |
| d5 | 0.5 | -0.5 | -0.5 | 0.5 | 0.5 | -0.25 | -0.5 | -0.25 |
| d6 | -0.5 | 0.5 | 0.25 | 0 | -0.25 | 0 | -0.5 | 0.25 |
| d7 | 0 | -0.5 | -0.25 | 0.25 | 0 | -0.25 | -0.25 | -0.5 |

### `wk`

| `wk` row | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---|---|---|---|---|---|---|---|
| d0 | 0.25 | 0.25 | 0 | 0.5 | 0.5 | -0.25 | 0.25 | 0.25 |
| d1 | -0.25 | -0.25 | 0 | 0.25 | -0.25 | 0.25 | 0.25 | -0.25 |
| d2 | -0.25 | 0.5 | 0.5 | 0.25 | -0.5 | 0.25 | -0.25 | 0.5 |
| d3 | 0.5 | 0 | 0.5 | 0.25 | -0.25 | 0.5 | -0.25 | -0.5 |
| d4 | 0 | 0.5 | 0.25 | -0.25 | 0.5 | 0 | -0.25 | -0.5 |
| d5 | -0.25 | 0.25 | 0.25 | -0.25 | 0.25 | 0.5 | -0.5 | -0.25 |
| d6 | 0 | 0 | -0.25 | -0.25 | -0.5 | 0.25 | 0.5 | -0.5 |
| d7 | 0.25 | -0.5 | -0.5 | 0.25 | -0.5 | 0.25 | -0.25 | 0 |

### `wv`

| `wv` row | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---|---|---|---|---|---|---|---|
| d0 | 0.5 | 0.5 | 0 | -0.25 | -0.25 | 0.5 | 0 | -0.5 |
| d1 | 0.5 | 0.5 | 0.5 | 0.25 | 0.5 | 0.25 | 0 | 0.5 |
| d2 | 0.25 | 0.25 | -0.25 | 0.25 | 0.5 | -0.5 | 0 | -0.25 |
| d3 | -0.5 | -0.5 | -0.25 | -0.5 | 0.25 | -0.25 | 0.25 | 0.5 |
| d4 | 0 | -0.5 | -0.5 | -0.25 | 0 | 0 | -0.25 | 0.5 |
| d5 | 0 | 0.5 | 0.5 | 0.25 | -0.5 | -0.25 | 0.25 | 0 |
| d6 | 0.5 | 0.25 | 0.5 | -0.5 | -0.25 | 0.25 | 0.25 | -0.25 |
| d7 | -0.5 | 0 | -0.5 | 0.25 | 0.5 | 0.25 | -0.5 | 0 |

### `wo`

| `wo` row | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---|---|---|---|---|---|---|---|
| d0 | -0.25 | 0 | 0.25 | -0.5 | -0.5 | 0 | 0.25 | -0.5 |
| d1 | 0.5 | 0 | 0.5 | 0 | 0.25 | 0.25 | 0 | -0.25 |
| d2 | 0.25 | -0.5 | 0.25 | 0 | -0.5 | -0.25 | -0.5 | 0.25 |
| d3 | 0.25 | -0.25 | 0.5 | -0.25 | -0.25 | 0.5 | -0.5 | -0.25 |
| d4 | -0.5 | -0.25 | 0.25 | -0.25 | 0 | 0 | -0.5 | -0.5 |
| d5 | -0.25 | 0 | -0.5 | 0.5 | 0.5 | 0 | 0.25 | 0.25 |
| d6 | -0.5 | 0.5 | -0.5 | 0.5 | 0.5 | 0.25 | -0.5 | 0.5 |
| d7 | 0.5 | 0.5 | 0.25 | -0.25 | 0 | 0 | 0.5 | -0.25 |

## 4.1 Build Q, K, V

`Q = input × wq`, `K = input × wk`, `V = input × wv`. Each result is 4 × 8.

Example: Q[pos 2, c0] = input row 2 · `wq` column 0

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | sum |
|---|---|---|---|---|---|---|---|---|---|
| input row 2 | 0.15 | 0.18 | -0.87 | 1.06 | -0.44 | -0.96 | -1.38 | 1.89 | |
| `wq` column 0 | 0.5 | -0.5 | 0.25 | 0 | 0.25 | 0.5 | -0.5 | 0 | |
| product | 0.075 | -0.09 | -0.2175 | 0 | -0.11 | -0.48 | 0.69 | 0 | **-0.13** |

### Q

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 1.13 | -1.05 | -1.63 | -0.60 | 0.77 | -0.98 | 1.08 | -1.16 |
| 1 | h | -1.22 | 1.22 | 1.98 | -0.69 | -2.22 | 1.46 | 1.14 | 1.68 |
| 2 | e | -0.13 | -1.43 | 0.35 | 0.28 | -0.80 | 0.22 | 0.34 | -0.50 |
| 3 | ␣ | 1.53 | -1.06 | -1.19 | 1.80 | 2.30 | -1.42 | -1.93 | -0.56 |

### K

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.49 | 0.14 | 0.77 | 1.14 | -0.69 | 0.35 | -1.57 | 1.94 |
| 1 | h | 1.68 | -0.58 | -0.25 | 0.49 | -0.30 | -0.61 | 1.25 | -0.99 |
| 2 | e | 1.45 | -1.85 | -0.86 | 1.34 | -0.52 | -0.03 | -0.54 | 0.18 |
| 3 | ␣ | -1.22 | 0.87 | 1.42 | -1.33 | 0.56 | 1.98 | -2.30 | -0.79 |

### V

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.84 | 0.40 | -1.37 | 2.01 | 1.92 | -1.16 | -0.85 | 0.03 |
| 1 | h | -0.57 | -2.07 | -1.15 | -2.18 | 0.48 | 0.84 | 0.02 | 0.61 |
| 2 | e | -2.22 | -1.19 | -1.85 | 0.29 | 1.65 | 0.66 | -1.15 | 0.89 |
| 3 | ␣ | -0.70 | 1.10 | 1.74 | 1.29 | -1.52 | -1.92 | 1.13 | 0.57 |

## 4.2 Split into 2 heads

The 8 columns are split into 2 heads of 4 columns. Each head works separately.

- **Head 0** uses columns 0–3 of Q, K, V.
- **Head 1** uses columns 4–7.

## 4.3 Scores = Q · Kᵀ / √4

Row `i`, column `j` says how much position `i` cares about position `j`.

Example: position 2's head-0 query is `[-0.13, -1.43, 0.35, 0.28]`.

| j | key (head 0) | Q·K | ÷ 2 = score |
|---|---|---|---|
| 0 t | [-0.49, 0.14, 0.77, 1.14] | 0.45 | 0.23 |
| 1 h | [1.68, -0.58, -0.25, 0.49] | 0.66 | 0.33 |
| 2 e | [1.45, -1.85, -0.86, 1.34] | 2.53 | 1.27 |
| 3 ␣ | [-1.22, 0.87, 1.42, -1.33] | -0.96 | -0.48 |

### Head 0 scores

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | -1.32 | 1.31 | 2.09 | -1.90 |
| 1 h | 0.75 | -1.80 | -3.33 | 3.14 |
| 2 e | 0.23 | 0.33 | 1.27 | -0.48 |
| 3 ␣ | 0.12 | 2.18 | 3.81 | -3.44 |

### Head 1 scores

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | -2.41 | 1.43 | -0.58 | -1.54 |
| 1 h | 1.76 | -0.23 | 0.40 | -1.15 |
| 2 e | -0.44 | 0.51 | 0.07 | -0.20 |
| 3 ␣ | -0.07 | -0.84 | -0.11 | 1.68 |

## 4.4 Causal mask

Every score where `j > i` is replaced with -1e9, so a position cannot see the future. After softmax those become 0.

### Head 0 masked

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | -1.32 | -1e9 | -1e9 | -1e9 |
| 1 h | 0.75 | -1.80 | -1e9 | -1e9 |
| 2 e | 0.23 | 0.33 | 1.27 | -1e9 |
| 3 ␣ | 0.12 | 2.18 | 3.81 | -3.44 |

### Head 1 masked

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | -2.41 | -1e9 | -1e9 | -1e9 |
| 1 h | 1.76 | -0.23 | -1e9 | -1e9 |
| 2 e | -0.44 | 0.51 | 0.07 | -1e9 |
| 3 ␣ | -0.07 | -0.84 | -0.11 | 1.68 |

## 4.5 Softmax

Softmax raises e to each score and divides by the row total, so each row becomes weights that sum to 1.

Example: position 2, head 0

| j | score | e^score | ÷ 6.21 = weight |
|---|---|---|---|
| 0 t | 0.23 | 1.26 | 0.203 |
| 1 h | 0.33 | 1.39 | 0.224 |
| 2 e | 1.27 | 3.56 | 0.573 |
| 3 ␣ | -1e9 | 0 | 0 |
| | | **6.21** | **1.000** |

### Head 0 weights

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | 1.000 | 0 | 0 | 0 |
| 1 h | 0.928 | 0.072 | 0 | 0 |
| 2 e | 0.203 | 0.224 | 0.573 | 0 |
| 3 ␣ | 0.020 | 0.160 | 0.819 | 0.001 |

### Head 1 weights

| i \ j | 0 t | 1 h | 2 e | 3 ␣ |
|---|---|---|---|---|
| 0 t | 1.000 | 0 | 0 | 0 |
| 1 h | 0.880 | 0.120 | 0 | 0 |
| 2 e | 0.190 | 0.492 | 0.317 | 0 |
| 3 ␣ | 0.122 | 0.057 | 0.117 | 0.704 |

## 4.6 Weighted mix of V

The head output is the weighted mix of the V vectors (in that head's 4 columns).

Example: position 2, head 0 = 0.203 × V[t] + 0.224 × V[h] + 0.573 × V[e]

| | c0 | c1 | c2 | c3 |
|---|---|---|---|---|
| 0.203 × V[t] | -0.17 | 0.08 | -0.28 | 0.41 |
| 0.224 × V[h] | -0.13 | -0.46 | -0.26 | -0.49 |
| 0.573 × V[e] | -1.27 | -0.68 | -1.06 | 0.17 |
| **head 0, pos 2** | **-1.57** | **-1.06** | **-1.60** | **0.09** |

### Head 0 output (uses V columns 0–3)

| pos | char | c0 | c1 | c2 | c3 |
|---|---|---|---|---|---|
| 0 | t | -0.84 | 0.40 | -1.37 | 2.01 |
| 1 | h | -0.82 | 0.22 | -1.35 | 1.71 |
| 2 | e | -1.57 | -1.06 | -1.60 | 0.09 |
| 3 | ␣ | -1.93 | -1.30 | -1.72 | -0.07 |

### Head 1 output (uses V columns 4–7)

| pos | char | c0 | c1 | c2 | c3 |
|---|---|---|---|---|---|
| 0 | t | 1.92 | -1.16 | -0.85 | 0.03 |
| 1 | h | 1.75 | -0.92 | -0.75 | 0.10 |
| 2 | e | 1.12 | 0.40 | -0.52 | 0.59 |
| 3 | ␣ | -0.62 | -1.37 | 0.56 | 0.54 |

## 4.7 Join the heads and multiply by `wo`

The two head outputs are placed side by side (head 0 → columns 0–3, head 1 → columns 4–7):

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.84 | 0.40 | -1.37 | 2.01 | 1.92 | -1.16 | -0.85 | 0.03 |
| 1 | h | -0.82 | 0.22 | -1.35 | 1.71 | 1.75 | -0.92 | -0.75 | 0.10 |
| 2 | e | -1.57 | -1.06 | -1.60 | 0.09 | 1.12 | 0.40 | -0.52 | 0.59 |
| 3 | ␣ | -1.93 | -1.30 | -1.72 | -0.07 | -0.62 | -1.37 | 0.56 | 0.54 |

Then `output = joined × wo`. Example: output[pos 2, d0] = joined row 2 · `wo` column 0

| | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | sum |
|---|---|---|---|---|---|---|---|---|---|
| joined row 2 | -1.57 | -1.06 | -1.60 | 0.09 | 1.12 | 0.40 | -0.52 | 0.59 | |
| `wo` column 0 | -0.25 | 0.5 | 0.25 | 0.25 | -0.5 | -0.25 | -0.5 | 0.5 | |
| product | 0.3925 | -0.53 | -0.40 | 0.0225 | -0.56 | -0.10 | 0.26 | 0.295 | **-0.62** |

### Attention output (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 0.34 | -0.71 | 2.14 | -1.58 | -0.30 | 1.23 | -1.34 | -2.21 |
| 1 | h | 0.18 | -0.51 | 1.72 | -1.32 | -0.12 | 1.06 | -1.06 | -1.92 |
| 2 | e | -0.62 | 0.53 | -0.79 | 0.28 | 1.24 | 0.05 | 0.46 | -0.24 |
| 3 | ␣ | 0.03 | 1.58 | -1.21 | 0.60 | 1.11 | 0.21 | 0.37 | 0.99 |

## Why attention?

This is the first step where positions share information. Each row is now a blend of itself and the positions before it. In head 0, `e` puts 57% of its weight on itself and splits the rest between `t` and `h`. `t` can only see itself, so it puts 100% there. Two heads let the model look for two different kinds of relationships at once, and `wo` mixes their results back together.

## What the trace shows

1. Q, K, V for every position
2. Per head: the score table, the masked table and the softmax weights
3. Per head: the output (weighted mix of V)
4. The joined heads and the final output after `wo`

---

# Step 5: Residual connection (`resid1`)

The attention output is added back to the block input. The block adds to the information instead of replacing it.

```
resid1 = block input + attention output
```

The **block input** is the embedding table from Step 2 (what went *into* `ln1`), not the LayerNorm output. `ln1` only fed attention; the un-normalized input is what gets added back.

## Worked example: position 2 (`e`)

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| block input (Step 2, row 2) | 0.20 | 0.20 | 0.00 | 0.50 | 0.00 | 0.00 | -0.20 | 0.60 |
| + attention output (Step 4, row 2) | -0.62 | 0.53 | -0.79 | 0.28 | 1.24 | 0.05 | 0.46 | -0.24 |
| **= `resid1`** | **-0.42** | **0.73** | **-0.79** | **0.78** | **1.24** | **0.05** | **0.26** | **0.36** |

For example, d0 = 0.20 + (−0.62) = −0.42.

## `resid1` (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 0.44 | -0.41 | 2.74 | -1.48 | -0.30 | 1.43 | -1.74 | -1.81 |
| 1 | h | 0.48 | -0.71 | 1.62 | -0.42 | 0.08 | 0.66 | -0.56 | -1.82 |
| 2 | e | -0.42 | 0.73 | -0.79 | 0.78 | 1.24 | 0.05 | 0.26 | 0.36 |
| 3 | ␣ | -0.07 | 1.58 | -1.11 | 0.70 | 1.11 | 0.61 | 0.37 | 0.99 |

## Why add instead of replace?

- **Nothing is lost.** The original "what am I + where am I" vector is still inside `resid1`. Attention only adds what it learned from earlier positions. If it has nothing useful to say, its output can stay near zero and the input passes through almost unchanged.
- **Easier to train.** The error signal can flow straight back through the addition to earlier layers. Without this shortcut, deep models are much harder to train.

Think of the 4 × 8 table as a running notebook: each block writes notes on top of what's already there instead of starting a new page.

## What the trace shows per row

1. The block input row
2. The attention output row
3. Their column-by-column sum (`resid1`)


---

# Step 6: LayerNorm (`ln2`), then feed-forward

Each vector is normalized again by `ln2`, then goes through `8 -> 20` (with bias), the GELU activation, then `20 -> 8` (with bias). Attention mixes information between positions. The feed-forward step transforms each position on its own.

The worked example follows **position 2 (`e`)**. All weights are illustrative. Numbers are computed in code and rounded to 2 decimals, so recomputing by hand may differ by about ±0.01.

## 6A. LayerNorm (`ln2`)

Same steps as `ln1` (Step 3), applied to `resid1`, with its own gain and bias.

### `ln2` parameters

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| gain | 0.9 | 1.1 | 1.0 | 1.2 | 0.8 | 1.0 | 1.1 | 0.9 |
| bias | 0.1 | 0.0 | -0.1 | 0.0 | 0.1 | 0.0 | 0.0 | -0.1 |

### Mean and variance of each `resid1` row

| pos | char | mean | variance | std |
|---|---|---|---|---|
| 0 | t | -0.14 | 2.292 | 1.514 |
| 1 | h | -0.08 | 0.943 | 0.971 |
| 2 | e | 0.28 | 0.384 | 0.619 |
| 3 | ␣ | 0.52 | 0.595 | 0.771 |

### Worked example: position 2

`resid1` row 2 = `[-0.42, 0.73, -0.79, 0.78, 1.24, 0.05, 0.26, 0.36]`, mean = 0.28, std ≈ 0.619

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| normalized | -1.12 | 0.73 | -1.72 | 0.81 | 1.56 | -0.37 | -0.03 | 0.14 |
| × gain | 0.9 | 1.1 | 1.0 | 1.2 | 0.8 | 1.0 | 1.1 | 0.9 |
| + bias | 0.1 | 0.0 | -0.1 | 0.0 | 0.1 | 0.0 | 0.0 | -0.1 |
| **`ln2` output** | **-0.91** | **0.80** | **-1.82** | **0.97** | **1.35** | **-0.37** | **-0.03** | **0.03** |

### `ln2` output (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 0.44 | -0.20 | 1.80 | -1.06 | 0.02 | 1.04 | -1.17 | -1.09 |
| 1 | h | 0.62 | -0.70 | 1.65 | -0.42 | 0.24 | 0.77 | -0.54 | -1.71 |
| 2 | e | -0.91 | 0.80 | -1.82 | 0.97 | 1.35 | -0.37 | -0.03 | 0.03 |
| 3 | ␣ | -0.59 | 1.51 | -2.22 | 0.28 | 0.71 | 0.11 | -0.22 | 0.45 |

## 6B. Feed-forward parameters

### `w1` (8 × 20)

Each row is an input dimension (d0–d7); each column is a hidden unit (h0–h19).

| `w1` row | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 |
|---|---|---|---|---|---|---|---|---|---|---|
| d0 | -0.5 | -0.5 | 0.25 | 0 | 0 | 0.25 | 0.25 | -0.5 | 0 | -0.5 |
| d1 | 0.5 | -0.25 | -0.5 | 0 | 0 | 0.25 | 0.5 | -0.25 | 0.5 | -0.5 |
| d2 | 0.5 | 0.5 | -0.5 | -0.25 | -0.25 | 0 | 0.5 | 0 | 0.5 | -0.25 |
| d3 | 0.25 | 0 | 0.25 | -0.25 | -0.5 | -0.5 | 0.5 | 0.5 | -0.25 | 0 |
| d4 | 0.25 | -0.5 | -0.5 | -0.25 | 0 | -0.25 | 0.25 | 0 | -0.25 | 0.5 |
| d5 | -0.5 | 0 | 0.5 | 0.25 | 0.5 | -0.5 | 0 | -0.5 | -0.5 | 0.5 |
| d6 | 0 | -0.5 | -0.5 | 0.5 | -0.5 | 0 | 0 | -0.5 | 0.25 | 0.25 |
| d7 | 0 | 0.5 | 0 | -0.5 | 0.25 | -0.5 | 0.25 | -0.5 | -0.25 | -0.25 |

| `w1` row | h10 | h11 | h12 | h13 | h14 | h15 | h16 | h17 | h18 | h19 |
|---|---|---|---|---|---|---|---|---|---|---|
| d0 | 0 | 0.5 | 0 | -0.5 | 0 | -0.5 | 0.25 | 0.5 | 0.5 | 0.25 |
| d1 | -0.25 | 0.25 | -0.25 | 0.25 | 0 | 0 | 0.5 | 0.5 | 0.5 | 0 |
| d2 | 0.5 | 0 | 0.25 | -0.25 | 0 | 0.5 | 0.5 | 0.5 | 0.5 | -0.5 |
| d3 | -0.25 | -0.5 | 0.5 | 0.25 | -0.5 | -0.25 | 0 | 0.5 | 0.5 | -0.25 |
| d4 | 0.25 | 0.25 | 0.25 | -0.25 | 0.5 | -0.5 | -0.25 | -0.5 | -0.5 | 0.5 |
| d5 | -0.5 | 0 | -0.5 | -0.25 | 0.5 | -0.25 | -0.25 | -0.5 | 0.25 | -0.5 |
| d6 | 0.5 | -0.5 | 0.5 | -0.5 | -0.5 | 0 | 0.5 | 0.5 | 0.25 | -0.5 |
| d7 | 0.5 | 0.25 | 0.25 | 0 | -0.25 | 0.5 | 0.5 | -0.25 | -0.25 | -0.25 |

### `b1` (20)

| h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.1 | 0 | 0.1 | 0 | 0.1 | 0 | 0 | 0.1 | 0 |

| h10 | h11 | h12 | h13 | h14 | h15 | h16 | h17 | h18 | h19 |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | -0.1 | 0.1 | 0.1 | 0.1 | -0.1 | -0.1 | -0.1 | 0 | 0 |

### `w2` (20 × 8)

Each row is a hidden unit (h0–h19); each column is an output dimension (d0–d7).

| `w2` row | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| h0 | 0.5 | -0.25 | -0.5 | 0.5 | -0.25 | 0.25 | -0.25 | 0 |
| h1 | -0.5 | 0.25 | 0.5 | 0.25 | 0.5 | 0.25 | 0 | 0.5 |
| h2 | 0 | -0.5 | 0 | 0.25 | -0.5 | -0.5 | 0.25 | 0 |
| h3 | 0 | 0.25 | 0.25 | 0.5 | -0.5 | 0.25 | 0 | -0.5 |
| h4 | -0.5 | -0.25 | 0.25 | -0.5 | 0 | 0.5 | -0.5 | -0.5 |
| h5 | 0.5 | -0.25 | 0.5 | -0.25 | 0.25 | -0.5 | 0.25 | 0.5 |
| h6 | -0.25 | 0.25 | -0.25 | -0.5 | -0.5 | 0 | 0 | -0.5 |
| h7 | -0.25 | 0.25 | -0.25 | -0.25 | -0.5 | -0.5 | 0.25 | -0.5 |
| h8 | 0.5 | 0 | -0.25 | 0.25 | -0.5 | -0.25 | 0 | 0.25 |
| h9 | -0.5 | -0.25 | -0.5 | -0.5 | -0.25 | -0.25 | 0.5 | -0.25 |
| h10 | -0.5 | 0.5 | 0 | -0.5 | -0.5 | -0.5 | 0.5 | 0 |
| h11 | 0.25 | 0.5 | 0 | 0.5 | 0 | 0.25 | 0.5 | -0.5 |
| h12 | 0.25 | 0.5 | 0.5 | 0.25 | 0 | -0.5 | 0.25 | 0 |
| h13 | 0.5 | -0.5 | -0.25 | 0.5 | 0.25 | 0.25 | 0 | 0.5 |
| h14 | 0.5 | 0.25 | 0.25 | -0.25 | -0.5 | 0.25 | -0.25 | -0.25 |
| h15 | -0.5 | -0.5 | -0.5 | -0.25 | -0.25 | 0 | 0 | -0.25 |
| h16 | 0 | 0.25 | 0.25 | 0.25 | -0.5 | -0.25 | 0.25 | 0.25 |
| h17 | -0.25 | -0.25 | 0.5 | 0.25 | -0.25 | -0.25 | -0.5 | 0.25 |
| h18 | 0.25 | 0 | 0.25 | 0 | 0 | 0.25 | 0.25 | 0 |
| h19 | 0 | -0.25 | -0.25 | 0.5 | -0.5 | -0.5 | 0.25 | -0.25 |

### `b2` (8)

| d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|
| -0.1 | 0 | 0.1 | -0.1 | 0 | -0.1 | 0 | 0.1 |

## 6C. Expand 8 → 20: `hidden = x × w1 + b1`

Example: h0 for position 2

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | sum | + b1[0] | = h0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ln2` row 2 | -0.91 | 0.80 | -1.82 | 0.97 | 1.35 | -0.37 | -0.03 | 0.03 | | | |
| `w1` column 0 | -0.5 | 0.5 | 0.5 | 0.25 | 0.25 | -0.5 | 0 | 0 | | | |
| product | 0.455 | 0.40 | -0.91 | 0.2425 | 0.3375 | 0.185 | 0 | 0 | 0.71 | 0.0 | **0.71** |

### Hidden, before GELU (4 × 20)

| pos | char | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.20 | 0.66 | 0.14 | 0.13 | 0.91 | 0.71 | 0.11 | -0.09 | 0.62 | -0.06 |
| 1 | h | -0.26 | -0.12 | 0.11 | 0.51 | 0.03 | 0.70 | 0.05 | 0.40 | 0.53 | 0.42 |
| 2 | e | 0.71 | -1.40 | -0.32 | -0.15 | -0.19 | -0.58 | 0.09 | 0.92 | -0.82 | 0.99 |
| 3 | ␣ | 0.13 | -1.31 | 0.09 | 0.10 | 0.69 | -0.27 | -0.07 | -0.11 | -0.73 | 0.34 |

| pos | char | h10 | h11 | h12 | h13 | h14 | h15 | h16 | h17 | h18 | h19 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.33 | 0.92 | -1.30 | -0.57 | 2.02 | 0.03 | -0.58 | -0.45 | 0.72 | -0.18 |
| 1 | h | -0.24 | 0.15 | -0.55 | -0.88 | 1.51 | -0.65 | -0.85 | 0.13 | 0.94 | -0.13 |
| 2 | e | -0.73 | -0.48 | 0.44 | 1.22 | 0.11 | -1.37 | -1.08 | -1.09 | -1.26 | 1.31 |
| 3 | ␣ | -1.22 | 0.24 | -0.57 | 1.30 | 0.37 | -1.14 | -0.69 | -1.24 | -1.01 | 1.19 |

## 6D. GELU

Applied to each of the 20 numbers on its own:

```
GELU(x) ≈ 0.5 · x · (1 + tanh(0.7979 · (x + 0.044715 · x³)))
```

Positive values mostly pass through; negative values are squashed toward 0 (dipping slightly below).

| x | -1.40 | -0.58 | 0.09 | 0.71 | 1.31 |
|---|---|---|---|---|---|
| GELU(x) | -0.11 | -0.16 | 0.05 | 0.54 | 1.19 |

Without GELU, the two matrix multiplies would collapse into one. GELU is what lets the network learn non-linear patterns.

### Hidden, after GELU (4 × 20)

| pos | char | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.08 | 0.49 | 0.08 | 0.07 | 0.74 | 0.54 | 0.06 | -0.04 | 0.45 | -0.03 |
| 1 | h | -0.10 | -0.05 | 0.06 | 0.35 | 0.02 | 0.53 | 0.03 | 0.26 | 0.37 | 0.28 |
| 2 | e | 0.54 | -0.11 | -0.12 | -0.07 | -0.08 | -0.16 | 0.05 | 0.76 | -0.17 | 0.83 |
| 3 | ␣ | 0.07 | -0.12 | 0.05 | 0.05 | 0.52 | -0.11 | -0.03 | -0.05 | -0.17 | 0.22 |

| pos | char | h10 | h11 | h12 | h13 | h14 | h15 | h16 | h17 | h18 | h19 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | t | -0.12 | 0.76 | -0.13 | -0.16 | 1.98 | 0.02 | -0.16 | -0.15 | 0.55 | -0.08 |
| 1 | h | -0.10 | 0.08 | -0.16 | -0.17 | 1.41 | -0.17 | -0.17 | 0.07 | 0.78 | -0.06 |
| 2 | e | -0.17 | -0.15 | 0.29 | 1.08 | 0.06 | -0.12 | -0.15 | -0.15 | -0.13 | 1.19 |
| 3 | ␣ | -0.14 | 0.14 | -0.16 | 1.17 | 0.24 | -0.15 | -0.17 | -0.13 | -0.16 | 1.05 |

## 6E. Shrink 20 → 8: `out = gelu × w2 + b2`

Example: output d0 for position 2 = (GELU row 2 · `w2` column 0) + b2[0] = 0.34 + (−0.1) = **0.24**

### Feed-forward output (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 1.04 | 0.65 | 1.26 | -0.65 | -0.72 | 1.02 | -0.27 | -0.70 |
| 1 | h | 1.01 | 0.32 | 0.78 | -0.64 | -1.03 | 0.08 | 0.07 | -0.41 |
| 2 | e | 0.24 | -0.84 | -1.41 | 0.64 | -0.79 | -0.82 | 0.64 | -0.36 |
| 3 | ␣ | 0.34 | -1.04 | -0.60 | 0.70 | -0.21 | 0.25 | -0.05 | -0.20 |

## Attention vs. feed-forward

Attention is the only step where rows read from other rows. In the feed-forward step, each row is processed alone; row 2's output depends only on row 2, and all rows share the same `w1`, `b1`, `w2`, `b2`. Roughly: attention gathers information from other positions, and the feed-forward step works on what was gathered. Expanding to 20 dimensions gives the network more room to work before squeezing back to 8.

## What the trace shows per row

1. The `ln2` input, mean, variance and output
2. The 20 hidden values before GELU
3. The 20 values after GELU
4. The 8-number feed-forward output


---

# Step 7: Second residual (`resid2`)

The feed-forward output is added back to `resid1`, the same way Step 5 added the attention output.

<span style="color:yellow;font-weight:600;font-size:18px">resid2 = resid1 + feed-forward output</span>

The input of this addition is `resid1` from Step 5, not the `ln2` output. `ln2` only fed the feed-forward step.

## Worked example: position 2 (`e`)

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| `resid1` (Step 5, row 2) | -0.42 | 0.73 | -0.79 | 0.78 | 1.24 | 0.05 | 0.26 | 0.36 |
| + feed-forward output (Step 6, row 2) | 0.24 | -0.84 | -1.41 | 0.64 | -0.79 | -0.82 | 0.64 | -0.36 |
| <span style="color:yellow;font-weight:600">= `resid2`</span> | **-0.18** | **-0.11** | **-2.20** | **1.42** | **0.45** | **-0.77** | **0.90** | **0.00** |

For example, d0 = −0.42 + 0.24 = −0.18.

## `resid2` (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 1.48 | 0.24 | 4.00 | -2.13 | -1.02 | 2.45 | -2.01 | -2.51 |
| 1 | h | 1.49 | -0.39 | 2.40 | -1.06 | -0.95 | 0.74 | -0.49 | -2.23 |
| 2 | e | -0.18 | -0.11 | -2.20 | 1.42 | 0.45 | -0.77 | 0.90 | 0.00 |
| 3 | ␣ | 0.27 | 0.54 | -1.71 | 1.40 | 0.90 | 0.86 | 0.32 | 0.79 |

<span style="color:red;font-weight:600">The block is finished here.</span> A model with more blocks would feed `resid2` into the next block. This model has one, so `resid2` goes straight to the output.

## What the trace shows per row

1. The `resid1` row
2. The feed-forward output row
3. Their column-by-column sum (`resid2`)

---

# Step 8: Final LayerNorm (`ln_f`)

Same steps as `ln1` (Step 3) and `ln2` (Step 6A), applied to `resid2`, with its own <span style="color:green;font-weight:600">gain</span> and <span style="color:green;font-weight:600">bias</span> (`ln_f.gain`, `ln_f.bias`, 8 numbers each).

<span style="color:yellow;font-weight:600;font-size:18px">output = gain × (x − mean) / √(variance + ε) + bias</span>

To keep the example short, the values below use the **starting** parameters: gain all 1s and bias all 0s. Then the output is just the normalized row.

## Worked example: position 3 (`␣`)

`resid2` row 3 = `[0.27, 0.54, -1.71, 1.40, 0.90, 0.86, 0.32, 0.79]`

| | |
|---|---|
| mean | 0.421 |
| variance | 0.763 |
| std | 0.874 |

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|
| x − mean | -0.151 | 0.119 | -2.131 | 0.979 | 0.479 | 0.439 | -0.101 | 0.369 |
| ÷ std = normalized | -0.17 | 0.14 | -2.44 | 1.12 | 0.55 | 0.50 | -0.12 | 0.42 |
| × gain (1.0) + bias (0.0) = **`ln_f` output** | **-0.17** | **0.14** | **-2.44** | **1.12** | **0.55** | **0.50** | **-0.12** | **0.42** |

For example, d3 = (1.40 − 0.421) / 0.874 = 1.12.

## `ln_f` output (4 × 8)

| pos | char | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | t | 0.63 | 0.08 | 1.76 | -0.98 | -0.48 | 1.07 | -0.93 | -1.15 |
| 1 | h | 1.10 | -0.23 | 1.75 | -0.71 | -0.63 | 0.57 | -0.30 | -1.54 |
| 2 | e | -0.12 | -0.05 | -2.08 | 1.44 | 0.50 | -0.69 | 0.93 | 0.06 |
| 3 | ␣ | -0.17 | 0.14 | -2.44 | 1.12 | 0.55 | 0.50 | -0.12 | 0.42 |

## Why normalize once more?

The residual stream has been adding up values since Step 2, so its numbers can be large (row 0 reaches 4.00). The output projection that follows turns these numbers into scores, so a stable scale keeps the scores from being dominated by whichever rows happened to grow the most.

---

# Step 9: Output projection (logits)

Now each 8-number vector must become **28 scores**, one per possible next character. The model uses the same table that turned characters into vectors in Step 2, read in the other direction:

<span style="color:yellow;font-weight:600;font-size:18px">logits = `ln_f` output × `tok_emb`ᵀ</span>

This is called <span style="color:red;font-weight:600">tied embeddings</span>: there is no separate output matrix. `tok_emb` is 28 × 8, so its transpose is 8 × 28, and a 4 × 8 table times an 8 × 28 table gives a **4 × 28** table of logits.

Each logit is the dot product of the `ln_f` row with one `tok_emb` row. A character whose embedding points in the same direction as the vector gets a high score. That is why the same table works for both reading and writing characters.

> The `tok_emb` table in Step 2 shows only some of its 28 rows. The worked example below uses the 8 rows that are shown (`␣`, `a`, `b`, `e`, `h`, `t`, `z`, and the extra id 27). <span style="color:red;font-weight:600">The real model computes all 28 columns the same way.</span> Because of this simplification, the percentages in Step 10 are for a reduced list and will not match the real model's 28-way output.

## Worked example: position 3 (`␣`), character `h`

logit for `h` = (`ln_f` row 3) · (`tok_emb[8]`)

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | sum |
|---|---|---|---|---|---|---|---|---|---|
| `ln_f` row 3 | -0.17 | 0.14 | -2.44 | 1.12 | 0.55 | 0.50 | -0.12 | 0.42 | |
| `tok_emb[8]` (`h`) | 0.2 | -0.5 | 0.1 | 0.9 | -0.3 | 0.0 | 0.4 | -0.1 | |
| product | -0.034 | -0.07 | -0.244 | 1.008 | -0.165 | 0.0 | -0.048 | -0.042 | **0.41** |

## Logits for position 3 (reduced list)

| char | ␣ | a | b | e | h | t | z | (extra) |
|---|---|---|---|---|---|---|---|---|
| logit | 0.11 | -0.86 | 0.22 | <span style="color:orange;font-weight:600">1.45</span> | 0.41 | -1.54 | 0.90 | -0.87 |

Logits are raw scores. They can be negative and do not sum to anything in particular.

## What the trace shows

1. The `ln_f` output (4 × 8)
2. The `logits` (4 × 28), one row per position

---

# Step 10: Softmax and the next character

Softmax raises e to each logit and divides by the total, exactly as in Step 4.5, so the 28 scores become 28 probabilities that sum to 1.

<span style="color:yellow;font-weight:600;font-size:18px">probability = e^logit / Σ e^logit</span>

<span style="color:red;font-weight:600">Only the last row (position 3, the space after `the`) is used to pick the next character.</span> Rows 0 to 2 are computed as well, but at generation time they only repeat predictions that the text already answers (row 0 predicts the character after `t`, and the text says it is `h`). During training they are exactly what the model learns from (see [training.md](training.md)).

## Worked example: position 3, reduced list

| char | logit | e^logit | ÷ 11.64 = probability |
|---|---|---|---|
| ␣ | 0.11 | 1.12 | 0.096 |
| a | -0.86 | 0.42 | 0.036 |
| b | 0.22 | 1.24 | 0.107 |
| e | 1.45 | 4.25 | <span style="color:orange;font-weight:600">0.366</span> |
| h | 0.41 | 1.50 | 0.129 |
| t | -1.54 | 0.22 | 0.018 |
| z | 0.90 | 2.46 | 0.212 |
| (extra) | -0.87 | 0.42 | 0.036 |
| | | **11.64** | **1.000** |

Here the highest probability goes to `e`. With the made-up weights in this document that is only an accident. <span style="color:red;font-weight:600">A trained model, given `the `, would put its probability on the first letters of the nouns (`c`, `d`, `f`, `h`, `o`, `p`)</span>, because that is what follows `the ` in the toy grammar.

## Choosing the character

The sampler (see `info.md`, section "Generation") turns the probabilities into one character:

- **Temperature** divides the logits before softmax. Below 1 makes the top choice more dominant, above 1 flattens the distribution. At 0 it always picks the largest.
- **Top-k** keeps only the k most likely characters.
- **Seed** makes the draw repeatable: <span style="color:red;font-weight:600">the same prompt, settings and seed always give the same character</span>.

The chosen character is appended to the text, and the whole forward pass runs again on the longer text (Step 1 to Step 10). If the text is longer than 16 characters, only the last 16 are used.

## What the trace shows

1. The 28 logits of the last position
2. The 28 probabilities of the last position (what the probability bars in the UI draw)
3. The chosen character, when generating

---

# Summary: the whole forward pass

| Step | Name | Input | Output |
|---|---|---|---|
| 1 | Tokenize | text | 4 ids |
| 2 | Embed | ids | 4 × 8 (`tok_emb` + `pos_emb`) |
| 3 | LayerNorm `ln1` | 4 × 8 | 4 × 8 |
| 4 | Attention | 4 × 8 | 4 × 8 (Q, K, V, 2 heads, `wo`) |
| 5 | Residual `resid1` | block input + attention | 4 × 8 |
| 6 | LayerNorm `ln2` + feed-forward | 4 × 8 | 4 × 8 (8 → 20 → 8) |
| 7 | Residual `resid2` | `resid1` + feed-forward | 4 × 8 |
| 8 | LayerNorm `ln_f` | 4 × 8 | 4 × 8 |
| 9 | Output projection | 4 × 8 | 4 × 28 logits (`tok_emb`ᵀ) |
| 10 | Softmax | last row of logits | 28 probabilities |
