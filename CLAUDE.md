# CLAUDE.md

## Project
An app that visualizes how a large language model works, using a real but tiny decoder-only transformer (about 1,000 parameters). Every parameter fits on screen. The user types text, steps through the model, and sees each intermediate value that produced the next token.

Stack: Angular 20 (standalone components, signals) and .NET 10 (ASP.NET Core Minimal API + SignalR).

## Model spec
- Decoder-only, character-level, 1 block, 2 heads (head size 4). Vocabulary 28: a-z, space, period.
- d_model 8, context 16, feed-forward 8 -> 20 -> 8, tied embeddings, learned positions, pre-LayerNorm. 1,004 parameters.
- Trained on a toy-grammar corpus, so output is only plausible in that narrow domain. Say so in the UI.
- Parameter counts are always computed per tensor, never hardcoded.

## Layout
```
src/llm/Llm.sln               .NET solution (Directory.Build.props, global.json)
src/llm/tiny/Llm.Core/         tokenizer, tensor math, forward pass, trace recorder, loss and hand-written backward pass (Training/) (no web deps)
src/llm/tiny/Llm.Api/          Minimal API + SignalR hub, thin layer over Llm.Core
src/llm/tiny/Llm.Trainer/      corpus generator, Adam, training loop, CLI (the backward pass itself is in Llm.Core/Training)
src/llm/tests/Llm.Tests/       unit and golden tests
src/llm/tests/Llm.Api.Tests/   API and training hub tests
src/client/tiny/              tiny Angular app (independent ng and npm root)
src/client/stories/           Stories Angular app (independent ng and npm root)
data/                         corpus.txt, weights.json, README.md (how they were made)
```
Stories model (below) adds `src/llm/stories/Llm.Stories.Core/`, `src/llm/stories/Llm.Stories.Trainer/`, `src/llm/stories/Llm.Stories.Api/`, tests in `src/llm/tests/Llm.Stories.Tests/` and `src/llm/tests/Llm.Stories.Api.Tests/`, `src/client/stories/` and `data/stories/`. The three Stories projects retain their `Llm.Stories.*` names and namespaces.

## Architecture rules
- Llm.Core is the single source of truth for the model. The API and UI never reimplement model math.
- The forward pass has a trace mode recording every intermediate value (embeddings, Q/K/V, attention, feed-forward, logits, probabilities). The UI renders traces; it does not recompute them.
- Weights are named, shaped tensors loaded from JSON. Parameter names are stable because the UI highlights by name.
- Generation is deterministic for a given seed.

## API (Llm.Api, http://localhost:5080)
Samples in `src/llm/tiny/Llm.Api/Llm.Api.http`; OpenAPI at `/openapi/v1.json` in Development.
- `GET /api/model`: config, vocabulary, per-tensor counts, and `capabilities` (request limits and defaults from `RequestLimits`, the same constants the validators use; the client reads them, never copies them).
- `GET /api/weights`: all values, named and shaped.
- `POST /api/forward`: text in, full trace out. Observes request cancellation.
- `POST /api/generate`: NDJSON stream. `streamVersion` 1 (default) is step-only; 2 adds `started`, then `step`s, then exactly one `completed` or `error`. Only `completed` means success. Cancellation is checked before each token.
- `POST /api/experiment`: text plus up to 8 modifications (`ablateHead`, `editWeight`, `swapToken`, one per target); returns `{ baseline, modified }` in the forward shape. Runs on a temporary copy.
- `POST /api/backward`: a training window of 2 to context length + 1 characters (inputs are all but the last, targets all but the first). Returns tokens, targets, per-position probability and loss, mean loss, the forward trace of the input, `activationGradients` (named and shaped like the forward trace) and `parameterGradients` (like `/api/weights`), all gradients of the mean loss. Optional `nudge` `{ tensor, index, step }` (step in [-1, 1], not 0, default in `capabilities.backward`) also returns old/new value, gradient, predicted (gradient x step) and actual change on a temporary copy. Observes cancellation; never changes the loaded weights. Errors are keyed `text`, `nudge.tensor`, `nudge.index`, `nudge.step`.
- Invalid input returns 400 ProblemDetails naming every invalid field under `errors`.

SignalR hub `/hubs/training` (one process-wide training slot, runs on a private copy, cancel or disconnect stops within one step):
- `Train(request)`: original stream of `started`, `progress` (with tensors and a sample), `completed`.
- `TrainLive(request)`: what the client uses. Latest-state stream (`LiveMailbox`, slow consumers never slow training): `started`, `progress` (losses), `snapshot` (tensors and sample, throttled by 250 steps and 1 s), `completed` (always after the final snapshot).
- Request fields, all optional: `seed`, `steps` (1 to 20000), `learningRate`, `batchSize`, `anyStartFraction`, `reportEvery`.
- Validation failures are a `HubException` with a JSON envelope `{"kind":"validation","version":1,"title":...,"errors":{...}}`; other failures are plain text.

## Screens (src/client/tiny, http://localhost:4200)
Four in-page tabs (Explore, Experiments, Training, Backprop); Explore and Experiments share a sticky prompt, Backprop has its own training-window box. Visited tabs stay mounted. Main pieces:
- Parameter map (canvas, table fallback, keyboard selectable), parameter values panel.
- Pipeline walkthrough with click-to-explain panels per stage (embeddings, LayerNorms, attention Q/K/V and worked example, feed-forward network diagram and neuron cards, LayerNorm 3 (`ln_f`) and logits as separate stages, softmax). All checked against the trace; client-only.
- Attention: heatmaps, arc diagrams, Q/K/V card.
- Generate: streamed text with timeline of steps.
- Experiments: ablate a head, edit a weight, swap a character; side-by-side comparison.
- Training: loss curve, parameter map of the training copy, samples, Compare panel (change from baseline).
- Backprop (`backprop/`, lazy `@defer`): loss per position, reverse stages from the loss to the embeddings with gradient tables, gradient parameter map (`ParamCanvas` mode `gradient`) with table fallback, and a nudge check. Renders `/api/backward` only; computes no gradients.
- Guided tour (`tour/`), first visit or "Take the tour".
- Client debounces forward requests by 200 ms and cancels superseded requests.

## Conventions
- C#: nullable reference types on, file-scoped namespaces, `float` for model math unless a test shows a precision problem.
- Angular: standalone components, signals, strict TypeScript. Draw the 1,000-cell parameter map on canvas, not SVG.
- Bootstrap CSS (no Angular Material); theme via `data-bs-theme`. Support light and dark, phone widths and keyboard focus from the start.
- Small, focused commits. Do not commit trained weights that were not produced by a documented, reproducible command.

## Testing and running
- Golden tests compare the C# forward pass to reference vectors (tolerance about 1e-5). Finite-difference gradient checks are mandatory before trusting any hand-written backprop.
- Before finishing a change: `dotnet test` in `src/llm/`; `npm test -- --watch=false --browsers=ChromeHeadless` and `npx ng build` in `src/client/tiny/`.
- Regenerate corpus and weights from the repo root (about 15 s): `dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt`, then `... -- train --seed 42 --out data/weights.json`. See `data/README.md`. `init-weights` writes untrained weights, which makes the UI's "trained on a toy grammar" notes wrong.
- Run: `dotnet run --project src/llm/tiny/Llm.Api`, then `npm start` in `src/client/tiny/`.

## Decisions (settled)
1. Training is in C# with hand-written backprop in Llm.Trainer; PyTorch is only an optional golden-test reference.
2. Character-level tokenizer behind an interface in Llm.Core.
3. Local hosting only.
4. Bootstrap, no Angular Material.

Open decisions: none. Ask before assuming.

## Development process
Follow [.github/DEVELOPMENT_PROCESS.md](.github/DEVELOPMENT_PROCESS.md):
1. Branch named after the case number (`001` for `case-001`).
2. `case-NNN.md` in `.github/user-cases/` (user story, acceptance criteria).
3. `implementation-NNN.md` (plan).
4. `note-NNN.md` (decisions, findings, follow-ups).
5. Implement and run the tests.
6. When the PR is created, tick **Done** in `.github/user-cases/user-cases.md`.

Do not start step 5 until the case has acceptance criteria and a plan. Put the case number in commit messages.

**Do not commit or push on your own.** Creating the branch is fine. Leave all case files, code and CLAUDE.md edits uncommitted for review. Commit or push only when asked, staging only the case's files (never `git add -A`).

## Notes for Claude
- Do not write code until the user asks. Until then, planning and documentation only.
- When a decision is settled, update this file.
