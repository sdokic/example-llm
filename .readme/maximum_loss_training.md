# How to Get Maximum Loss in the Training UI

If your goal is to get the maximum possible loss during training (make the model perform as badly as possible):

- **Seed:** Any value. The seed only changes the random initialization. Some seeds may start slightly worse than others, but the effect is usually small.
- **Steps:** Set to a very small number, such as **1**. More training steps generally reduce loss.
- **Learning Rate:** Use an extreme value near the upper limit (**1.0**) to make training unstable. Depending on the implementation, this can cause the loss to stay high or even increase.

## Example Configurations

| Goal | Seed | Steps | Learning Rate |
|--------|--------|--------|--------|
| Keep loss near random guessing | 42 | 1 | 0.001 |
| High loss after training | 42 | 10 | 1.0 |
| See unstable/diverging behavior | 1 | 100 | 1.0 |
| Reproduce the trained model | 42 | Default settings | Default settings |

For this toy character model, the highest loss is usually observed:

1. Immediately after random initialization (before meaningful training).
2. With too-large learning rates that cause optimization to fail.
3. With very few training steps.

### Suggested Demo Settings

```text
Seed: 1
Steps: 200
Learning rate: 1.0
```

Watch whether the loss increases or oscillates instead of decreasing. If the implementation uses gradient clipping or Adam, it may remain stable even at a learning rate of 1.0.
