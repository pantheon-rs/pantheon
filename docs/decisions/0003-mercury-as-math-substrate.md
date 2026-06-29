# 0003: Mercury As The Math Substrate

Status: proposed  
Date: 2026-06-29

## Decision

`mercury` is the foundational math repository for `pantheon-rs`.

It should provide a metis-like trace contract in Rust:

- numeric execution
- AD execution
- symbolic tracing
- sparsity analysis
- derivative evaluators
- optimization-facing derivative contracts

## Dependency Posture

`mercury` should wrap external crates rather than expose them as the whole public
architecture.

Likely initial dependencies:

- `ad_trait` for pure-Rust AD baseline
- `nalgebra` for fixed-size vectors, matrices, rotations, and generic scalar math
- `faer` internally for larger dense numeric solves where useful
- a minimal internal sparse pattern representation, with adapters later

## Rationale

Directly coupling every higher layer to `ad_trait`, `nalgebra`, or `faer` would
make it hard to add symbolic tracing, sparse derivative callbacks, or Enzyme/codegen
paths later. The public contract should be owned by `mercury`; external crates are
backend choices.

## Non-Goals

- Do not clone all of CasADi before producing useful math APIs.
- Do not expose a tensor-deep-learning API as the primary model interface.
- Do not make aerospace concepts part of the generic math substrate.

## Success Criteria

- A physics function can be written once over a `mercury` scalar trait.
- The same function can run as `f64`, forward AD, reverse AD, and symbolic trace.
- The derivative APIs can produce dense derivatives early and sparse derivatives
  later without changing model code.
