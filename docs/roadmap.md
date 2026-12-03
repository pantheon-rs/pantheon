# Roadmap

This roadmap is intentionally staged around risk. The math substrate should prove
the execution model before higher layers depend on it.

## Phase 0: Organization And Tooling

- Create org-level docs and decision records.
- Establish repo naming and boundaries.
- Choose common Nix/Cargo tooling pattern.
- Create `mercury` repository.

## Phases 1-4: Mercury

`mercury` proves the execution model (numeric, derivatives, symbolic trace,
sparsity, optimization interfaces) before higher layers depend on it. Its
backend choice and phase plan live in the mercury repo
([architecture](https://github.com/pantheon-rs/mercury/blob/main/docs/architecture.md)),
not here, so this page does not drift when mercury changes direction.

## Phase 5: Physics Port

- Port stateless physics into `vulcan`.
- Keep physics generic over `mercury` scalar and matrix types.
- Validate against existing C++ behavior.
- Add benchmark cases for EoM, atmosphere, gravity, interpolation, and mass props.

## Phase 6: Shared Execution Primitives

- Build `atlas` clocks, shared run descriptors, and common execution data
  structures.
- Add deterministic seed and replay primitives at the platform level.
- Define generic module interfaces that can represent plant modules and future
  flight-code modules.

## Phase 7: Plant Simulation Module

- Build `icarus` as the plant simulation module.
- Add plant-model component lifecycle.
- Add plant-model signal declarations and scheduling constraints.
- Add deterministic stepping for non-flight-code physics components.
- Keep generic orchestration concerns out of `icarus`.

## Phase 8: Orchestration, Logging, And Visualization

- Build `medusa` as the high-level orchestration platform.
- Add generic module lifecycle and execution.
- Add logging and run metadata.
- Add graph and signal visualization hooks.
- Add telemetry formats and replay tooling.
- Connect to Daedalus-style analysis workflows.
