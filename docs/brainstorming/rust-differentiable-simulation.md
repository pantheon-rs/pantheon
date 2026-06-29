# Rust Differentiable Simulation Brainstorm

This note captures current thinking before the repo interfaces harden.

## Motivation

The stack should support:

- differentiable simulation
- fast scientific computing
- memory-safe aerospace software
- deterministic replay
- trim, linearization, MDO, and system identification
- transition from MIL/SITL toward HITL-compatible execution

The C++ stack proved the architecture direction. Rust may make the lower layers
cleaner because traits, ownership, strong typing, and Cargo work well with a
generic math substrate.

## Core Bet

The stack needs a middle layer between external math crates and application code.
That layer is `mercury`.

`ad_trait` can provide an AD backend. It should not be the architecture.
`nalgebra` or `faer` can provide linear algebra kernels. They should not define
the complete modeling language.

## Execution Split

Model authors should write:

```rust
fn model<T: Scalar>(x: &State<T>, p: &Params<T>) -> Output<T>
```

The system decides whether `T` is:

- `f64`
- forward AD
- reverse AD
- symbolic trace scalar
- future generated/compiled backend

At the system level, there are separate execution lanes:

- plant model lane: `mercury`, `vulcan`, `icarus`
- flight code lane: future repos for FSW and GNC executable modules
- orchestration/tooling lane: `atlas`, `medusa`, and `daedalus`

The plant model lane is differentiable. The flight code lane is mission-critical
software and should not be mixed into plant code. The orchestration/tooling lane
executes and observes generic modules from either lane.

## Hard Problems

- Symbolic IR design
- Sparse derivative detection
- Graph coloring
- Hessian-of-Lagrangian callbacks for NLP solvers
- Smooth vs nonsmooth operation policy
- Linalg derivative behavior, especially solve/factorization
- Fixed-size vs dynamic matrix ergonomics
- Clean module boundary between plant model code and future flight code
- Generic orchestration that does not become plant-specific
- Avoiding allocation in hot-loop simulation code
- Making deterministic replay a property of the runtime, not an afterthought

## Naming Notes

Organization: `pantheon-rs`

Math repo: `mercury`

Orchestration repo name: `medusa`.

Repo names should not all include the organization name.

## Useful Existing Principles

- Separate plant/model, component/physics, initialization/runtime.
- Draw from graph theory for data architecture.
- Keep the hot path deterministic and bounded.
- Treat exact sensitivities as a first-class modeling output.
- Tooling and visualization should consume generic graph/signal structure.
