# Trace Contract

The trace contract is the shared rule that makes one model usable for numeric
simulation, automatic differentiation, symbolic sparsity analysis, trim,
linearization, and optimization.

## Core Rule

Model code is written over `mercury` primitives rather than raw standard-library
floating-point operations.

Good:

```rust
let cd_extra = mercury::where_(mach.gt(a_sonic), k * (mach - a_sonic), T::zero());
```

Risky:

```rust
if mach > a_sonic {
    cd += k * (mach - a_sonic);
}
```

The `if` version is a runtime value branch. For symbolic execution, `mach` has no
numeric value at trace time, so one branch would be baked into the graph.

## Structural Vs Value

Structural data:

- loop bounds
- matrix dimensions
- component topology
- signal names and shapes
- mode flags
- units and coordinate frames

Value data:

- floating-point states
- controls
- parameters
- disturbances
- table interpolation values

Structural data should be fixed before tracing or stepping. Value data flows
through numeric, AD, or symbolic execution.

## Requirements

- Every differentiable math operation has a `mercury` entry point.
- Branches over traced values use explicit selection primitives.
- Loops over traced values are avoided; loops over fixed structure are allowed.
- Linalg operations declare shape and derivative behavior.
- Nonsmooth operations are explicit about derivative policy.
- Symbolic tracing can recover dependency structure and sparsity.

## Nonsmooth Policy

The system should distinguish:

- smooth operations, such as `sin`, `cos`, `exp`, `sqrt`
- piecewise operations, such as `where_`, `min`, `max`, `abs`, `clamp`
- smoothed approximations, such as `smooth_abs`, `smooth_max`
- non-differentiable structural choices, which are not allowed in traced value flow

The API should make these choices visible. Hidden nonsmoothness is a debugging
problem for optimizers and linearization.
