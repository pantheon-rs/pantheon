# Mercury architecture

Mercury lets model code be written once and used two ways: as native `f64`
arithmetic for simulation, and as a CasADi graph for derivatives, code
generation and optimization. It is the Rust counterpart of Metis, built on
CasADi's official Rust bindings: CasADi owns differentiation, sparsity, code
generation, integrators and solvers; Mercury owns the write-once contract and
the evaluation paths.

## Source layout

Sources are grouped by category, as Metis groups its headers; tests mirror
the same folders, one test binary per category. Every module keeps a flat
public path (`mercury::interp`, `mercury::Function`), re-exported from
`lib.rs`, so the folders organize the code without lengthening paths.

| Folder | Contents |
| --- | --- |
| `symbolic/` | `Float`, `Sym`, `Function`, compiled functions, graph inspection, sparsity, diagnostics, structural transforms, the CasADi lock |
| `math/` | calculus, finite differences, discrete integrals, spacing, logic, smooth surrogates, spectral operators, quadrature rules, polynomial chaos |
| `solvers/` | fixed-size linear algebra, dense LU, sparse linear solves, eigen-decomposition, root finding, implicit functions |
| `interpolation/` | gridded tables and their CSV form, scattered RBF interpolation |
| `dynamics/` | integrator steps, adaptive IVP solves, differentiable ODE solves, definite integrals, sensitivity selection |
| `optimization/` | `Opti` (options, scaling, sweeps) and optimal-control transcriptions |

Quaternions, rotations, the comparisons and `if_else`, the norms, solves
and symmetric eigen-decomposition in `linalg`, and the spacing rules live
in the flight-safe `atlas` crate and
are re-exported here (`mercury::quaternion`, `mercury::if_else`, ...).
Mercury keeps the allocating and fallible wrappers around them, such as
`linspace` returning a `Vec` and `select` over slices.

`error.rs` and the feature-gated `testing.rs` stay at the crate root. Tests
that need a process of their own (`compile_build_dir`, `compile_failure`,
`threads`) stay single files in `tests/`.

## The write-once contract

Models are generic functions over [`Float`](../api/mercury/trait.Float.html):

```rust
# use mercury::Float;
fn drag<T: Float>(v: T, rho: T, cd_a: T) -> T {
    v * v.abs() * rho * cd_a * 0.5
}
```

- **`f64`** runs the code natively and never touches CasADi.
- **`Sym`** records each operation as a CasADi SX node.

`Float` is [`atlas::Float`](../api/atlas/trait.Float.html), re-exported:
`Copy`, arithmetic with `Self` and `f64`, the math functions, and hooks
for dense solves. Code written against it builds without CasADi and
runs on the flight target, and Mercury still traces it, because `Sym`
implements `Float`. The Mercury operations that need CasADi on one lane,
`Function::call` and `Interpolator` lookups, dispatch on the concrete type
(`symbolic/scalar.rs`, `Lane`): `f64` evaluates natively, `Sym` records
nodes, and any other `Float` is an `Error::Invalid`. Calling a math
method on a concrete `Sym` (`x.sin()` outside generic code) needs `Float`
in scope: `use mercury::Float`.

The `f64` lane computes every math function with `libm` (through Atlas), so
it gives the same bits on every platform. CasADi's VM uses the platform's
C library, so native and traced values of transcendental functions can
differ in the last bit or two.

Ordinary Rust controls **structure**: loop counts, sizes and
configuration all run while tracing and are unrolled into the graph.
**Values** cannot drive an `if`. Branch on values with `if_else` and the
comparison functions from `atlas::logic`. They return `1`/`0` in the scalar type,
as CasADi does, and evaluate both arms.

Argument checks that depend on values use `Float::constant`: always
known for `f64`, and known for a `Sym` that is a numeric constant. A value
known on either lane is checked the same way, so `geomspace` rejects a zero
endpoint natively and in a trace alike; a value only known at evaluation is
not checked, and the docs of each such function say what it then gives.

Each primitive has a single generic implementation. `mercury::testing`
(the `testing` feature) checks a generic model natively against traced, and
its CasADi Jacobian against finite differences; `tests/symbolic/scalar.rs` uses it on
every operation, including NaN, ±0 and ±∞.

## Fixed-size vectors and matrices (`solvers/linalg.rs`)

Model code uses nalgebra's statically sized types (`Vector3<T>`,
`Matrix3<T>`, `SMatrix<T, R, C>`) with `T: Float`. `Float` implies
nalgebra's arithmetic bounds, so everything nalgebra builds from arithmetic
works on both lanes, and runs the same operations in the same order: `f64`
and traced results agree bit for bit. The `f64` lane stays on the stack;
`cargo bench -p mercury --bench linalg_f64` counts its allocations.

- `Sym` never implements nalgebra's `RealField` or `ComplexField`. Their
  algorithms (`norm`, `lu`, `try_inverse`, ...) compare values to pivot or
  branch, and a branch taken while tracing would be baked into the graph.
  They do not compile for `T: Float`; use `linalg::norm`, `normalize` and
  `inner`, written once over `Float` in Atlas.
- `linalg::solve`, `inv`, `det`, `pinv` and `eig_symmetric` come from
  Atlas and are the exception to one arithmetic path; the lanes agree to
  rounding, not bit for bit. `?` turns a `LinalgError` into
  `Error::Linalg`.
  - `solve`, `inv` and `pinv`: `f64` pivots natively, allocation-free, and
    returns `LinalgError::Singular` on a singular (for `pinv`,
    rank-deficient) matrix. `Sym` emits CasADi's `solve` as one
    operation, so no pivot is baked into the graph, and a singular input
    evaluates to non-finite values.
  - `det` returns a value on both lanes, never an error: exactly zero for
    an exactly singular `f64` matrix, CasADi's `det` traced.
  - `eig_symmetric`: Jacobi rotations on `f64`, branch-free closed forms
    (`solvers/eigen.rs`) traced, up to 3x3 and `LinalgError::TooLarge`
    above that. A singular symmetric matrix is not an error; it has a zero
    eigenvalue.
- `linalg::eig` (general matrices) takes only `f64`.
- `Float` requires `PartialEq` through nalgebra's `Scalar`. On `Sym` it panics: `==` cannot
  compare values that do not exist while tracing. Model code compares with
  `eq`/`ne` and branches with `if_else`. A lint cannot enforce this, because
  generic code writes `T == T` without knowing `T`; the panic fires on the
  first trace instead.
- Matrices are column-major, like `Function` arguments and `Matrix`, so a
  matrix crosses the boundary as `as_slice()` and comes back through
  `linalg::from_column_major` or `Matrix::to_smatrix`.

## Tracing (`symbolic/sym.rs`)

`Function::trace` and `Opti` open a per-thread **frame** that owns the SX
nodes created during the trace; a trace's frame lasts for the closure, an
`Opti`'s for the `Opti`. A `Sym` is a `Copy` handle of the form (frame id, index).
The rules:

- A `Sym` is valid only inside the frame that created it. Using it elsewhere,
  or outside any trace, panics. A silently wrong graph is the alternative.
- Frames nest. A trace inside a trace gets its own frame, and the outer
  frame's symbols are rejected inside it, just as CasADi rejects free
  variables.
- A guard removes the frame even if the model panics, so the thread stays
  usable. Removal is by id, so frames dropped out of order leave the others
  intact; only the newest frame's symbols are usable.

## Functions (`symbolic/function.rs`)

A `Function` owns its CasADi function together with its input symbols and
output expressions. Derivatives are built symbolically from those
expressions (`jacobian`, `gradient`, `hessian`) and return new `Function`s
with the same inputs, so they compose: a Jacobian of a Hessian is fine.

Inputs and outputs are matrices. `trace` declares column vectors and takes
output lengths from the body; `trace_shaped` declares `(rows, cols)` for
each input and output. Model code always sees and returns elements
column-major, and numeric arguments are column-major slices checked against
`rows * cols` at every boundary (`eval`, `call`, `eval_into`). Jacobians
vectorize both sides column-major; gradients take the shape of the input.

Directional derivatives (`jvp`, `vjp`, `hessian_vector_product`,
`lagrangian_hessian_vector_product`) and `hessian_lagrangian` return
functions that take the original inputs followed by their seeds or
multipliers, each shaped like the side it seeds, so they never form a full
Jacobian or Hessian. `jacobian_with` assembles a block Jacobian from forward
or reverse sweeps; `AdMode::for_block` picks the side with fewer sweeps.
`select_sensitivity_regime` refines that choice with Metis' thresholds and a
horizon length, and returns its `SensitivityRecommendation` so callers can
inspect it before `sensitivity_jacobian` builds the Jacobian.

`Function::call::<T>` evaluates a function inside generic model code. With
`T = f64` it evaluates numerically. With `T = Sym` it inserts a call into the
current trace. Models can therefore be assembled from functions without
writing the code twice.

`Function::integrator` wraps a CasADi integrator (CVODES, IDAS, RK,
collocation) as a function of the initial state and parameters. The
integrator enters the SX graph as one call node, so it composes and
differentiates (through the solver's sensitivities) like any function,
without MX. Reverse sweeps through it run the solver's adjoint;
`OdeOptions::checkpointing` sets the CVODES/IDAS checkpoint spacing and
interpolation a long-horizon adjoint uses. `Function::mass_matrix_integrator`
solves `M y' = f` the same way as a semi-explicit DAE on IDAS; structurally
zero rows of `M` mark algebraic states. CasADi cannot generate C for
integrators, so such functions run on the VM only.

`Function::implicit` wraps CasADi's Newton rootfinder the same way: the
solution `x` of `G(…, x, …) = 0` becomes a function of `G`'s other inputs
that composes as a call node and differentiates by the implicit function
theorem. CasADi's convergence tests drop NaN, so the rootfinder sees `G`
with its residual set to `+∞` wherever the residual or its Jacobian is not
finite, solves with sparse LU, and runs full Newton steps that converge only
on the residual (no step test or backtracking). A non-finite step then
leads to a failed factorization: a failed solve is an error, never a
returned iterate.

`Function::save` and `to_bytes` write CasADi's serialization behind a
`mercury-function-v1` header with its length and FNV-1a checksum, so a
truncated or altered file is rejected before CasADi parses it. Loading
evaluates the CasADi function on fresh SX symbols to rebuild the output
expressions, so a loaded function differentiates, composes and compiles
like a traced one. Bytes without the header load as a bare CasADi
serialization.

Names are validated as C identifiers at the boundary, because they become
symbols in generated code.

## Sparsity (`symbolic/sparsity.rs`)

CasADi tracks which elements of every expression are structural nonzeros.
`Sparsity` is a plain Rust copy of such a pattern in compressed-column form;
nonzero `k` is the `k`-th entry of `triplets()`, column by column, and every
sparse value buffer uses that order.

`jacobian_sparsity` and `hessian_sparsity` find a block's pattern without
forming it. `sparse_jacobian` and `sparse_hessian` return a `Function` of the
original inputs whose single output is the column of nonzero values, along
with the pattern and CasADi's colorings: forward colors group Jacobian
columns, reverse colors group rows, and Hessians get a star coloring.
`nan_sparsity` probes a black-box `f64` function by NaN propagation and
never calls CasADi; NaN-discarding code (`max`, comparisons) hides
dependencies from it, so prefer the traced pattern when there is one.

Structural diagnostics (`symbolic/diagnostics.rs`) work on patterns alone, in plain
Rust: a maximum matching gives the structural rank, and the variables a
`StructuralReport` calls deficient are the Dulmage–Mendelsohn
underdetermined part, not whole connected components.
`symbolic/transforms.rs` builds on the same matching: `block_triangularize` needs a
perfect one (otherwise `Error::Invalid`) and returns blocks in solve order,
and `alias_eliminate` substitutes constant-coefficient linear rows in SX
and returns the reduced system with a function that reconstructs the full
variable vector.

## Evaluation paths

| Path | Use | Cost |
| --- | --- | --- |
| native `f64` | simulation | none beyond the arithmetic |
| `Function::eval` (CasADi VM) | one-off and setup evaluation | a few µs of conversion per call |
| `CompiledFunction::eval_into` | repeated evaluation, derivatives in loops | about native speed, no allocation |

`Function::compile` generates C for the function with dense outputs,
compiles it with `$CC` (default `cc`) at `-O3`, and loads it.
`Function::compile_sparse` keeps each output's pattern, so `eval_into`
writes only the nonzeros of each output. `symbolic/compiled.rs`
(the one module allowed `unsafe`) calls CasADi's generated-code ABI
using argument, result and work buffers that the `CompiledFunction` owns,
after checking every length against the function's signature.
`Function::c_source` returns the same C for ahead-of-time builds.

## Optimization (`optimization/opti.rs`)

`Opti` is SX end to end. Its variables and parameters are `Sym`s in its own
frame, so objectives and constraints are ordinary generic `Float` code, and
`Function::call` composes into them. Variables are returned already
multiplied by their scale; the solver sees `x / scale`, constraints and
objectives divided by their scales, and simple variable bounds as
`lbx`/`ubx`. A frozen variable is a parameter. `solve` stacks the problem
into one SX function `(x, p) -> (f, g)` and calls `nlpsol("ipopt")`, or the
plugin chosen in `SolveOptions` (`qpsol("qpoases")` only after checking the
problem is a QP, since CasADi builds one from a nonquadratic problem
without complaint). It does not use CasADi's MX-based `Opti`, so no MX is
built; integrators enter as call nodes, as in any traced function. An unavailable solver plugin is
`Error::Invalid` before anything is built.

A solve that IPOPT does not report as successful is `Error::Solve` with the
solver's statistics; no solution values are returned.

Optimal-control transcriptions (`optimization/transcription.rs`) are bookkeeping on top
of an `Opti`: a `Transcription` holds the node grid and the state and control
`Sym`s it created in that problem, and each method adds its dynamics as
ordinary constraints built from generic `Float` model code. They take the
`Opti` by `&mut` per call rather than holding it. A method builds every
defect before adding any, so a failed call leaves the problem unchanged. Multiple
shooting is the exception to inline model code: it traces the dynamics once
into their own function for a CasADi integrator, which enters the problem as
a call node per interval, so its dynamics may use only their arguments.

## Threads

CasADi is not safe to call from two threads at once, even on unrelated
graphs: building or dropping SX and DM matrices updates its process-wide
sparsity cache and non-atomic reference counts on shared nodes. Mercury
holds one process-wide lock (`symbolic/lock.rs`, reentrant on a thread) on every
path into CasADi: a whole `Function::trace`, every `Function` method that
builds or evaluates CasADi objects (including
sparsity, sparse derivatives, `map`, serialization, graph export and ODE
integrators), and cloning and dropping a `Function`. An `Opti` holds it for
its whole lifetime, because its symbols are SX that problem code builds
outside any method, and a `Solution` holds it while it exists.
Tracing and VM evaluation therefore run one thread at a time;
`CompiledFunction` calls generated C, not CasADi, and runs in parallel.
Code that uses the re-exported `casadi` crate directly bypasses the lock.

## Errors

Boundary failures are values (`Error`): `Shape` for wrong counts or lengths,
`Invalid` for meaningless requests, `Casadi` with CasADi's own message,
`Compile` for code generation, compilation or loading, `Solve` for a solver
that ran but did not succeed. Mercury never returns
partial outputs as success. Panics are reserved for programming errors:
misusing a `Sym`, or indexing out of range.

## Dependencies

- `casadi`: CasADi's official Rust crate. It is pinned by git revision
  until published, and the native libraries and generated bindings come from
  `nix/casadi.nix` through `CASADI_RUST_GEN`. Mercury re-exports `casadi` as
  an escape hatch.
- `libloading`: loads compiled functions.
- `nalgebra` (without default features) and `num-traits`: the fixed-size
  matrix types and the `Zero`/`One` traits their arithmetic needs.

## Design rules

These rules come from problems found in Metis. They hold for every new
module.

| Rule | Metis problem it prevents |
| --- | --- |
| Trace SX scalars. Use MX only where CasADi needs it, and never build it element by element. | `Eigen::Matrix<casadi::MX>` produced scalarized MX graphs. MX's VM is about 5× slower than SX on the flight model. |
| `Sym` is `Copy`. | Reference-counted symbolic types forced `.clone()` throughout generic code. |
| One generic implementation per algorithm, tested native-versus-traced. | Numeric and symbolic `interpn` disagreed on the fill value. |
| Unsupported requests are errors. | N-D nearest interpolation silently computed linear. |
| Convert in bulk at the boundary. Hot paths use the compiled ABI. | Per-element conversion dominated `Function` evaluation. |
| Compilation is an explicit setup step. | There was no JIT policy, so everything ran on the VM. |
| The `f64` lane never calls CasADi unless the model explicitly calls a `Function`. | Numeric table lookups crossed into CasADi. |

## Rejected alternatives

- **Enzyme on nightly Rust, with Mercury owning every derivative rule.**
  Rejected because it re-implements what CasADi already provides (AD,
  sparsity, codegen, solvers) on a pinned nightly toolchain that is fragile
  to maintain.
- **MX as the traced type.** Rejected because it is slower to evaluate, and
  CasADi recommends SX for scalar-heavy model code.
- **Numeric evaluation through `DM`.** Rejected because every operation
  crosses the FFI boundary; native `f64` is the numeric lane.

Timings for each evaluation path come from `cargo bench -p mercury`.
