---
name: angular-20-client
description: >
  How to write Angular code in src/client/tiny/ (Angular 20, standalone components,
  signals, Karma tests). USE FOR: new or changed components, services, routes,
  styles and unit tests in the Angular app. DO NOT USE FOR: deciding what a
  model screen shows (use add-visualization), API contracts (use
  add-api-endpoint), or model math (lives in Llm.Core only).
---

# Angular client (Angular 20)

Local environment: Angular CLI 20.3.8, Node 24.11, npm 11.6. Stay on Angular 20
APIs. Before writing code, read `src/client/tiny/package.json`, `angular.json` and one
existing component, and follow what is there.

For model screens, load `add-visualization` too. It decides what a view claims
and which renderer to use. This skill covers how the code is written.

## Components
- Standalone only. No NgModules. Set `changeDetection: ChangeDetectionStrategy.OnPush`.
- `input()`, `input.required()`, `output()`, `model()`, `computed()`. No `@Input`/`@Output` decorators.
- `effect()` only for side effects such as canvas drawing. Derive values with `computed()`.
- Built-in control flow: `@if`, `@for` (always with `track`), `@switch`. No `*ngIf`/`*ngFor`.
- `inject()` instead of constructor injection.
- Templates over about 5 lines go in a separate `.html` file; same for styles.
- Use `host: {}` in the decorator, not `@HostBinding`/`@HostListener`.
- Lazy-load routes with `loadComponent`.

## State and data
- Signals hold state. RxJS only for real streams: SignalR, streamed `/api/generate` steps, debounced input.
- Services are `providedIn: 'root'` and own all HTTP. Components never call `fetch` or `HttpClient`.
- Prefer `httpResource` for reads that depend on signals. Use `HttpClient` for POSTs such as `/api/forward`.
- Define typed interfaces for API payloads in one place (for example `src/client/tiny/src/app/api/models.ts`) mirroring the API. Do not hand-edit them to differ from the server.
- Tensors are addressed by their stable parameter name. Selection state is a tensor name signal in a shared service, so the pipeline view and parameter map stay linked.
- One service wraps the SignalR hub (`/hubs/training`) and exposes signals. Clean up with `takeUntilDestroyed` or `DestroyRef`.
- The client renders traces. It never recomputes model values.

## Canvas components
- A presentational component takes a flat `Float32Array` plus a name-to-offset map as inputs.
- Redraw in an `effect`. Size the backing store with `devicePixelRatio`. Use `ResizeObserver`.
- Hit-testing and color scales are pure functions in their own file so they can be unit tested.
- Keyboard: a roving focused-cell index with arrow keys, visible focus, and a text or table fallback (`aria-live` summary).

## Styling
- Bootstrap CSS (no Angular Material, no ng-bootstrap unless CLAUDE.md says so). Use Bootstrap grid, utilities and components; keep custom CSS for canvas and model-specific views.
- Themes use `data-bs-theme="light|dark"` on `<html>`, defaulting from `prefers-color-scheme` and stored by a small theme service. Model-specific colors (weight scales) are custom properties defined per theme. No hardcoded colors in components.
- Mobile first. Check at 400px wide with no horizontal page scroll. Wide grids scroll inside their own container.
- `font-variant-numeric: tabular-nums` where digits align. Respect `prefers-reduced-motion`.

## TypeScript
- Strict mode stays on. No `any`; use `unknown` and narrow. Prefer `readonly` and `as const`.
- Typed reactive forms if forms are needed; for a single text box a signal is enough.

## Testing (Karma + Jasmine)
- Specs sit next to the file: `*.spec.ts`.
- Test pure helpers first (scales, hit-testing, formatters, name-to-offset lookups).
- Component tests use `TestBed` with `fixture.componentRef.setInput(...)` and `await fixture.whenStable()`. Provide services with `provideHttpClient()` + `provideHttpClientTesting()` or a stub exposing signals.
- Do not snapshot canvas pixels. Assert on the drawn state through the pure functions and on the accessible fallback.
- Karma needs a browser. Use headless in CI: `npm test -- --watch=false --browser=ChromeHeadless`.

## Before finishing
Run in `src/client/tiny/`:
```
npm test -- --watch=false --browser=ChromeHeadless
npx ng build
```
Report failures with their output. Update the Testing section of CLAUDE.md once the real commands exist.

## Don't
- No model math, softmax, or attention in the client.
- No `any`, NgModules, `*ngIf`/`*ngFor`, or `@Input`/`@Output` decorators.
- No `subscribe` without cleanup.
- No charting library unless D3 scales or layout are needed.
