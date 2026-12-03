# 0003: Mercury As The Math Substrate

Status: accepted (scope); backend list superseded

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

`mercury` wraps external crates rather than exposing them as the public
architecture. Which backend it wraps is mercury's decision and is recorded in
mercury's own `docs/architecture.md`. The original candidate list (`ad_trait`,
`nalgebra`, `faer`) is superseded.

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
