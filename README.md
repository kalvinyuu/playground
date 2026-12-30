# Playground

Preact views and simulation logic for the LAS chamber and playground.

- `src/PlaygroundView.tsx` — weights lab, candidate/eval UI
- `src/ChamberView.tsx`, `src/ChamberArt.tsx` — live homeoSociety chamber
- `src/PromotionsView.tsx` — review queue, promotions and rollback
- `src/SimulationsView.tsx`, `src/simulations/` — sandbox simulators

It is not a standalone app: Horo imports these views (`../../playground/src/*`),
and Carbon serves the playground/simulation APIs and imports
`playground/src/simulations`.

No model weights or math live here; weights stay in Python (`ai/las`).

## Test

```bash
bun test
```

(from this folder, after `bun install`).
