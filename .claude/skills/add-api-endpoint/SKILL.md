---
name: add-api-endpoint
description: Project rules for adding or changing an endpoint in Llm.Api, including SignalR hubs and streaming (/api/model, /api/weights, /api/forward, /api/generate, /api/experiment, the training hub). Use together with the dotnet-10-api skill, which covers how the .NET code is written.
---

# Add an API endpoint (project rules)

`Llm.Api` is a thin layer over `Llm.Core`. For the mechanics of writing the endpoint
(minimal API structure, `TypedResults`, DTO records, OpenAPI metadata, Problem Details,
`CancellationToken`, `.http` file) follow the **dotnet-10-api** skill. This skill adds
only what is specific to this app.

## Steps
1. **Contract first.** State route, method, request and response DTOs and error cases, and add them to "API surface" in CLAUDE.md.
2. **Model logic goes in `Llm.Core`.** If the behavior does not exist there, add it with tests first. No model math in `Llm.Api`.
3. **Implement** the endpoint following dotnet-10-api. Validate input against the model config: text length at most the context length, every character inside the vocabulary, temperature > 0, top-k between 1 and the vocabulary size, seed optional.
4. **Streaming** (`/api/generate`): Server-Sent Events, one message per generated step carrying that step's full trace. Stop work on cancellation.
5. **SignalR** (`/hubs/training`): dotnet-10-api excludes hubs, so follow these rules here. Messages carry step number, loss and a weight snapshot with stable tensor names. Throttle snapshots so the client is not flooded (for example every N steps or at most 10 per second). Hub methods accept a `CancellationToken` or stop on disconnect.
6. **Test** with `WebApplicationFactory`: success, validation failure, and same-seed determinism.
7. **Client.** Add or update the typed method in `src/client/tiny/` so the UI never builds URLs by hand.

## Rules
- Same request plus same seed gives the same response.
- Weight and trace payloads use stable tensor names; they drive highlighting in the UI.
- Do not add a database or EF Core. Weights load from `data/weights.json` at startup.
- Do not add a service layer for its own sake. Inject `Llm.Core` types (model, tokenizer, sampler) directly behind small interfaces only where tests need a fake.
- Enable CORS only for the Angular dev origin in development.
- No auth or other infrastructure unless the user asks.
