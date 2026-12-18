# example-llm

Apps that show how a large language model works, one small enough to see completely.

There are two models and two apps. They are independent, and you can run them together.

| | Tiny (teaching app) | Stories |
|---|---|---|
| Model | Decoder-only transformer, 1,004 parameters, character-level | Larger model trained on TinyStories, token-level |
| What it shows | Every parameter and every intermediate value of a forward pass; a training and a backprop view | Writing stories, next-token candidates, attention, tokens, training run |
| API | http://localhost:5080 | http://localhost:5090 |
| Client | http://localhost:4200 | http://localhost:4300 |

The tiny model is trained on a toy grammar (sentences like `the cat ran.`), so its output is plausible only in that narrow domain.

## Stack

- .NET 10 (ASP.NET Core Minimal API, SignalR), see `src/llm/global.json` for the SDK version
- Angular 20 (standalone components, signals), Bootstrap
- Node.js and npm for the clients

## Layout

```
src/llm/tiny/Llm.Core/              model math, tokenizer, forward trace, backward pass (no web dependencies)
src/llm/tiny/Llm.Api/               Minimal API and SignalR hub over Llm.Core
src/llm/tiny/Llm.Trainer/           corpus generator, Adam, training CLI
src/llm/stories/Llm.Stories.*/      core, trainer and API of the stories model
src/llm/tests/                      unit, golden and API tests
src/client/tiny/                    Angular app for the tiny model
src/client/stories/                 Angular app for the stories model
data/                               corpus, weights, and how they were made (see data/README.md)
```

`Llm.Core` is the single source of truth for the model. The API and the UI never reimplement model math: the UI renders traces returned by the API.

## Run

Run all commands from the repository root. Each app needs two terminals: one for the API and one for the client.

### Tiny model

```
dotnet run -c Release --project src/llm/tiny/Llm.Api
```
```
cd src/client/tiny
npm install
npm start
```

Open http://localhost:4200. Release is recommended because Debug is about ten times slower for training.

### Stories model

```
dotnet run --project src/llm/stories/Llm.Stories.Api
```
```
cd src/client/stories
npm install
npm start
```

Open http://localhost:4300. The API needs `data/stories/weights.bin` and `data/stories/tokenizer.json`. `weights.bin` is not in git; see `data/stories/README.md` for how to produce it. If the model is missing, the app says so and shows the commands.

### From VS Code

`.vscode/tasks.json` has tasks "Start API", "Start Angular" and "Start API and Angular" (tiny app). See `.readme/run-apps.md`.

## Test and build

```
# .NET tests (unit, golden, API)
cd src/llm
dotnet test

# Angular tests and build, tiny app
cd src/client/tiny
npm test -- --watch=false --browsers=ChromeHeadless
npx ng build

# Angular tests and build, stories app
cd src/client/stories
npm test -- --watch=false --browsers=ChromeHeadless
npx ng build
```

## Regenerate the tiny model's data

Takes about 15 seconds. The same seed gives the same files.

```
dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt
dotnet run --project src/llm/tiny/Llm.Trainer -- train --seed 42 --out data/weights.json
```

Do not use `init-weights` for the app: it writes untrained weights, which makes the UI's "trained on a toy grammar" notes wrong.

## API

The tiny API has an OpenAPI document at `/openapi/v1.json` in Development, and request samples in `src/llm/tiny/Llm.Api/Llm.Api.http`. Main endpoints: `GET /api/model`, `GET /api/weights`, `POST /api/forward`, `POST /api/generate` (NDJSON stream), `POST /api/experiment`, `POST /api/backward`, and the SignalR hub `/hubs/training`.

## Contributing

Work follows `.github/DEVELOPMENT_PROCESS.md`: a branch and case files per change (`.github/user-cases/`). See `CLAUDE.md` for conventions and settled decisions.
