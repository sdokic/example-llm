# Stories client

A separate Angular app for the stories model (case 027). It is independent of `src/client/tiny/` (the 1,004-parameter teaching app) on purpose: different model, different screens, own `node_modules`, own tests. Some small plumbing (NDJSON reader, theme service) is written twice rather than shared, so `src/client/tiny/` never has to change.

## Run
From the repository root, in two terminals:

```
dotnet run --project src/llm/stories/Llm.Stories.Api      # http://localhost:5090 (needs data/stories/weights.bin and tokenizer.json)
cd src/client/stories && npm install && npm start   # http://localhost:4300, proxies /api to 5090
```

Both apps can run together: the teaching app uses 4200 and 5080. If the API is not running, or has no model, the app says so and shows the commands to run (Retry re-checks). Use `Stories__ManagedMultiply=true` for the API to reproduce the texts in `data/stories/README.md` exactly.

## Checks
```
npm test -- --watch=false --browsers=ChromeHeadless
npx ng build
npm run check:no-model-math     # fails if sources contain Math.exp, Math.log, Math.sqrt, Math.tanh, Math.random or softmax
```

## Structure (`src/app/`)
- `api/`: `models.ts` (contracts of case 026), `stories-api.service.ts` (every URL, typed errors, streaming `generate`), `ndjson.ts`, `generation-events.ts` (record validation and order).
- `state/`: `model.store.ts` (availability, model, limits), `write-form.ts` (validation from the API limits), `write.store.ts` (form and the run state machine: idle, connecting, writing, completed, stopped, failed).
- `shell/`: theme (`stories-theme` in localStorage, system preference by default), notices strip, availability states.
- `write/`: the Write page, form, story view and the timeline of the last run.
- `bars/`: the candidate bars used by Next token and the timeline.
- `next/`: the Next token screen and `NextStore` (typed text and picked token ids kept apart).
- `training/`: the Training screen (summary, SVG loss and learning-rate charts, tables, limits) and `TrainingStore`. Read-only; the data comes from `GET /api/stories/training-run`. On Write, `write/copy-check.*` marks passages that also occur in the training slice.
- `attention/`: the Attention screen (heatmap grid on canvas, large head view, table, `AttentionStore`) and the pure drawing functions in `heatmap.ts`.
- `tokens/`: the Tokens screen (text box and chips, detail panel, vocabulary browser) and its three stores.

Every limit and default comes from `GET /api/stories/model`; the client keeps no copy. Later cases add routes in `app.routes.ts` and `NAV_ITEMS` in `app.ts`.
