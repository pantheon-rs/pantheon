# Architecture Overview

`pantheon-rs` is organized around two execution lanes and a shared
orchestration/tooling lane.

1. The plant model lane is in scope now: `mercury` provides differentiable math,
   `vulcan` provides stateless aerospace physics, and `icarus` packages that
   physics into a plant simulation module.
2. The flight code lane is out of scope for now: future repos may hold executable
   mission-critical FSW and GNC modules. They should stay separate from plant
   model code.
3. The orchestration/tooling lane glues modules together: `atlas` provides
   shared execution data structures and clocks, the orchestration platform
   `medusa` manages generic module lifecycle/execution/logging, and `daedalus`
   visualizes signals, graphs, telemetry, and replay.

The bottom-up traceability rule still applies inside the plant model lane:
traceability starts in `mercury`, is preserved by `vulcan`, and is exposed as a
plant module through `icarus`.

## Execution Modes

The same model code should support these modes by construction:

| Mode | Purpose |
| --- | --- |
| `f64` numeric | Hot-loop simulation, Monte Carlo, real-time execution |
| forward AD | Small Jacobians, directional derivatives, exact local sensitivities |
| reverse AD | Gradients for many-input/few-output functions |
| symbolic trace | Sparsity, graph inspection, CSE, generated derivative evaluators |
| finite difference | Testing and diagnostics only |

The implementation should hide backend details behind `mercury` contracts. User
model code should not be coupled directly to a specific AD or linear algebra crate.

## Lanes

```text
plant model lane
  icarus
    plant simulation module, non-flight-code components
  vulcan
    stateless aerospace physics over generic scalar and matrix types
  mercury
    scalar contract, linalg facade, AD backends, symbolic trace, sparsity, solvers

flight code lane
  future repos
    FSW and GNC executable modules, mission-critical algorithms

orchestration and tooling lane
  daedalus
    visualization, analysis, replay UI
  medusa
    generic module lifecycle, execution, logging, high-level orchestration
  atlas
    common simulation/test/execution platform structures, clocks, schemas
```

## Design Principles

- Traceability starts at the numerics layer and is preserved upward.
- Structural information is explicit: dimensions, shapes, loop bounds, modes, and
  component wiring are not hidden in floating-point values.
- Floating-point values flow through numeric, AD, or symbolic execution.
- Hot-loop execution is bounded, deterministic, allocation-free where practical,
  and replayable.
- Plant model code and flight code are separate lanes.
- Generic orchestration executes modules; it does not make plant or flight code
  assumptions.
- Tooling quality follows from architecture: named signals, graph structure,
  schema-aware logs, and deterministic replay are not optional extras.
