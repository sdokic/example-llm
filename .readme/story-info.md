# The TinyStories model

Updated: 2026-12-13

A small language model that continues children's stories. It has about 1.33 million parameters and trains on a CPU. It is separate from the 1,004-parameter teaching model, which it does not change.

## The model

| Setting | Value |
|---|---|
| Blocks | 4 |
| Hidden width (`d_model`) | 128 |
| Attention heads | 8 |
| Feed-forward width | 512 |
| Context | 128 tokens |
| Vocabulary | 4,096 (byte-level BPE) |
| Parameters | 1,331,968 |

It is a decoder-only transformer. Each block has causal attention followed by a GELU feed-forward layer, both with LayerNorm before them and a residual connection around them. The output layer reuses the input embeddings.

The tokenizer has 4,096 tokens: the 256 byte values, one end-of-story token and 3,839 learned merges. It is built once from the training slice and then frozen. It averages about 4 characters per token.

Training is written in C#, with a hand-written backward pass checked against numerical gradients. It uses the Adam optimizer with gradient clipping. The learning rate rises at the start, then decreases to 10% of its peak.

## Where the code is

```text
src/llm/stories/Llm.Stories.Core/     model, tokenizer, matrix math, sampling
src/llm/stories/Llm.Stories.Trainer/  data preparation and training
src/llm/stories/Llm.Stories.Api/      web API
src/client/stories/                   web app
data/stories/                         tokenizer, training output, results
```

## Train it

You need the .NET 10 SDK and about 16 GB of RAM. No GPU or Python is needed. Run all commands from the repository root.

### 1. Get the data

Download `TinyStories-train.txt` and `TinyStories-valid.txt` from the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) into the repository root. The training file is about 1.9 GB. Do not commit these files.

### 2. Prepare the data

This takes the first 20 MB of stories, builds the tokenizer and converts the text to token ids.

```powershell
$trainer = 'src/llm/stories/Llm.Stories.Trainer'
dotnet run -c Release --project $trainer -- make-slices
dotnet run -c Release --project $trainer -- train-tokenizer
dotnet run -c Release --project $trainer -- encode --input data/tinystories/train-20mb.txt --out data/stories/train.tokens.bin
dotnet run -c Release --project $trainer -- encode --input data/tinystories/valid-2mb.txt --out data/stories/valid.tokens.bin
```

Only the first stories of each file are used, so this is not a random sample. Stories that appear in the validation slice are left out of the training slice.

| Slice | Size | Stories | Tokens |
|---|---|---|---|
| `train-20mb.txt` | 20 MB | 22,175 | 5,014,130 |
| `valid-2mb.txt` | 2 MB | 2,386 | 495,403 |

SHA-256 of the slices:

- `train-20mb.txt`: `50329eb7424c1248277134dfdadc8d0d8b81ae94d5c744b3bf6d07fa05908ee5`
- `valid-2mb.txt`: `31b7e889de036f09b106191e85648d96eb7349b9133f3dc4ec43eb6ec8c1eaa0`

### 3. Train

```powershell
dotnet run -c Release --project $trainer -- train --steps 12000 --lr 0.002 --seed 42 --managed
```

This takes about 1.5 hours on a laptop. A checkpoint is saved every 5 minutes. To stop, press Ctrl+C. To continue, run the same command with `--resume` added.

`--managed` makes a resumed run give exactly the same result as an uninterrupted one on the same machine. Without it, the faster MKL library is used if it is available, but that guarantee does not apply.

### 4. Generate a story

```powershell
dotnet run -c Release --project $trainer -- generate --prompt "Once upon a time, a little dog" --seed 42 --managed
```

To see how much of the output was copied from the training text, save the story without the prompt to a file and run:

```powershell
dotnet run -c Release --project $trainer -- copy-check --text-file data/stories/sample.txt
```

## Use it in the browser

The web app is separate from the teaching app. It has five screens: Write, Tokens, Next, Training and Attention.

Start the API (http://localhost:5090):

```powershell
dotnet run -c Release --project src/llm/stories/Llm.Stories.Api
```

In a second terminal, start the web app (http://localhost:4300):

```powershell
cd src/client/stories
npm install
npm start
```

## Results

| Measure | Value |
|---|---|
| Validation loss before training | 8.34 |
| Validation loss after 12,000 steps | 2.35 |
| Training time | 1 hour 31 minutes |
| Average training speed | about 4,500 tokens per second |
| Peak memory | 265 MiB |

Measured on an i7-1360P laptop. Memory is not a problem; compute is the limit.

## Limits

- It only continues stories in the TinyStories style. It is not a chatbot.
- It drifts off topic, repeats itself and contradicts itself.
- It copies some short phrases, and sometimes whole sentences, from the training stories.
- The results come from one training run on one machine.

## License

The TinyStories data is licensed under `cdla-sharing-1.0`. Keep this notice with any copy or write-up of these experiments.

Full commands, settings and results are in [data/stories/README.md](data/stories/README.md).
