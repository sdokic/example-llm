# Training Loss vs Validation Loss

**Training loss** and **validation loss** measure the same thing (how wrong the model's predictions are), but on different data.

## Training Loss
- Calculated on the data the model is actively learning from.
- The optimizer uses this loss to update the model's weights.
- It almost always decreases as training progresses.

Example:
- Training sentence: `"the cat ran."`
- Model predicts next characters.
- Errors on that sentence contribute to **training loss**.

## Validation Loss
- Calculated on a separate set of data that the model never trains on.
- Used to evaluate whether the model has learned general patterns rather than memorizing the training data.
- Does **not** affect weight updates.

Example:
- Validation sentence: `"a dog walked."`
- The model is tested on it, but no learning occurs.
- Errors contribute to **validation loss**.

## What the relationship tells you

### Good learning
```text
Training Loss   = 0.40
Validation Loss = 0.44
```
Both are low and close together. The model generalizes well.

### Underfitting
```text
Training Loss   = 2.5
Validation Loss = 2.6
```
Both are high. The model hasn't learned enough yet.

### Overfitting
```text
Training Loss   = 0.05
Validation Loss = 1.2
```
Training loss is very low, but validation loss is much higher. The model has memorized the training data and performs poorly on new examples.

## In your Tiny LLM page

The document reported approximately:

```text
Training Loss   ≈ 0.396
Validation Loss ≈ 0.437
```

The gap is only about **0.04**, which is very small. That indicates the tiny transformer learned the grammar and generalizes reasonably well to the held-out validation sentences.

## Simple analogy

Think of studying for an exam:

- **Training loss** = your score on the practice questions you've already seen.
- **Validation loss** = your score on new questions that look similar but weren't in the practice set.

A good model does well on both. A model that only memorizes does great on practice questions but poorly on new ones.
