---
name: add-visualization
description: Build or change an Angular screen or component that visualizes the model (parameter map, pipeline walkthrough, attention heatmap, probability bars, generation timeline, training view, experiments).
---

# Add a visualization

The UI renders traces from the API. It never recomputes model math.

## Steps
1. Name the single claim the view makes (for example "which earlier tokens this token reads"). If a sentence would say it faster, do not build the view.
2. Identify the trace fields it needs from `POST /api/forward`. If a field is missing, extend the API (see add-api-endpoint) instead of deriving it client-side.
3. Create a standalone component with signals for state and a presentational child for drawing. Keep data fetching in a service.
4. Choose the renderer:
   - Parameter map and any grid over about 200 cells: canvas.
   - Small diagrams, arrows, labeled flows: inline SVG.
   - Text and controls: plain HTML.
5. Cross-view linking: selecting a pipeline step or tensor emits a tensor name; the parameter map highlights cells by that name.
6. Label everything: arrows say what flows, cells show name, index and value on hover and on keyboard focus.

## Quality bar
- Light and dark themes through CSS custom properties; sequential and diverging scales readable in both (negative blue, positive orange for weights).
- Works at 400px wide; no horizontal page scroll (wide grids scroll inside their own container).
- Keyboard operable with visible focus; canvas views expose an accessible text summary or a table fallback.
- Respect `prefers-reduced-motion` for animations.
- Show real values from the loaded model; mark any sample data as sample.

## Rules
- Tabular numbers (`font-variant-numeric: tabular-nums`) wherever digits align.
- Do not add a charting library unless D3 scales or layout are needed; Angular templates and canvas do the drawing.
