# Roadmap

This roadmap is intentionally staged around risk. The math substrate should prove
the execution model before higher layers depend on it.

## Phase 0: Organization And Tooling

- Create org-level docs and decision records.
- Establish repo naming and boundaries.
- Choose common Nix/Cargo tooling pattern.
- Create `mercury` workspace skeleton.

## Phase 1: Mercury Numeric Core

- Define scalar trait and math operation surface.
- Choose initial linear algebra facade.
- Implement `f64` numeric execution.
- Add small fixed-size vector/matrix utilities.
- Add derivative-checking utilities based on finite difference.

## Phase 2: AD Baseline

- Integrate `ad_trait` behind `mercury` traits.
- Support forward-mode dense Jacobians.
- Support reverse-mode gradients.
- Support Hessians or Hessian-vector products for scalar objectives.
- Benchmark scalar-heavy and matrix-heavy kernels.

## Phase 3: Symbolic Trace And Sparsity

- Implement symbolic scalar and expression graph.
- Add shape-aware symbolic matrix expressions.
- Add dependency analysis.
- Add Jacobian and Hessian sparsity detection.
- Add graph coloring and compressed derivative evaluation.
- Add graph export for inspection.

## Phase 4: Optimization Interfaces

- Implement root finding and trim utilities.
- Implement linearization utilities.
- Add NLP problem builder.
- Add IPOPT integration behind a feature.
- Support sparse Jacobian and Hessian-of-Lagrangian callbacks.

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
