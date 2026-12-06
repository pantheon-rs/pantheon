# Sparsity and structure

Large models are sparse: each residual touches a few variables, each output
depends on a few inputs. Mercury reads that structure from the traced graph
and uses it three ways: cheaper derivatives, smaller equation systems, and
diagnostics that say which quantities a model cannot determine. All of it
works from the pattern alone, before any numbers are involved.

## Sparsity patterns

A [`Sparsity`](../../api/mercury/struct.Sparsity.html) is a
compressed-column pattern. Get one from a function with
[`sparsity_in`](../../api/mercury/struct.Function.html#method.sparsity_in),
[`sparsity_out`](../../api/mercury/struct.Function.html#method.sparsity_out),
[`jacobian_sparsity`](../../api/mercury/struct.Function.html#method.jacobian_sparsity)
and [`hessian_sparsity`](../../api/mercury/struct.Function.html#method.hessian_sparsity),
or build one with `Sparsity::dense` and `Sparsity::from_triplets`.

```rust
use mercury::Function;

// y = (x0 x1, x2): the Jacobian has three structural nonzeros.
let f = Function::trace("f", &[("x", 3)], &["y"], |x| {
    let x = &x[0];
    vec![vec![x[0] * x[1], x[2]]]
})?;
let pattern = f.jacobian_sparsity(0, 0)?;
assert!(pattern.has_nz(0, 0) && pattern.has_nz(0, 1) && pattern.has_nz(1, 2));
assert!(!pattern.has_nz(0, 2) && !pattern.has_nz(1, 0));
# Ok::<(), mercury::Error>(())
```

[`spy`](../../api/mercury/struct.Sparsity.html#method.spy) prints the
pattern as text, [`density`](../../api/mercury/struct.Sparsity.html#method.density)
and [`structural_rank`](../../api/mercury/struct.Sparsity.html#method.structural_rank)
summarize it, and [`nan_sparsity`](../../api/mercury/fn.nan_sparsity.html)
finds the pattern of a black-box numeric function by NaN propagation.
Code that discards a NaN hides the dependency: `max(x0, x1)` at `[1, 0]`
reports no dependency on `x0`. For models with comparisons, branches or
`min`/`max`, use the traced `jacobian_sparsity` when the model can be
traced.

## Sparse derivatives

[`sparse_jacobian`](../../api/mercury/struct.Function.html#method.sparse_jacobian)
and [`sparse_hessian`](../../api/mercury/struct.Function.html#method.sparse_hessian)
return a [`SparseJacobian`](../../api/mercury/struct.SparseJacobian.html) or
[`SparseHessian`](../../api/mercury/struct.SparseHessian.html): a function
that returns only the structural nonzeros, the pattern they belong to, and
graph [`Coloring`](../../api/mercury/struct.Coloring.html)s of that pattern
as information. A coloring with `c` colors means the Jacobian can be
recovered from `c` directional derivatives: forward colorings group inputs
and replace one sweep per input, reverse colorings group outputs and replace
one sweep per output;
[`compression`](../../api/mercury/struct.Coloring.html#method.compression)
reports that ratio. Few nonzeros per row usually, but not always, give few
colors.

Compile the value function for repeated evaluation. To solve with the
Jacobian, evaluate the value function at the point of interest, pair the
nonzeros with the pattern in
[`SparseMatrix::new`](../../api/mercury/linsolve/struct.SparseMatrix.html#method.new),
and pass that to [`solve_sparse`](linear-algebra.md#large-numeric-systems);
re-evaluate when the point changes.

## Structural transforms

For a residual system `r(x) = 0`:

- [`alias_eliminate`](../../api/mercury/struct.Function.html#method.alias_eliminate)
  removes trivial equations like `x = y + c` and `x = c` by substitution,
  returning the reduced system and a function that reconstructs every
  variable ([`AliasElimination`](../../api/mercury/struct.AliasElimination.html)).
- [`block_triangularize`](../../api/mercury/struct.Function.html#method.block_triangularize)
  finds the block lower-triangular ([`Blt`](../../api/mercury/struct.Blt.html))
  order: a sequence of small [`Block`](../../api/mercury/struct.Block.html)s
  solvable one after another instead of one large simultaneous system.
- [`structural_analysis`](../../api/mercury/struct.Function.html#method.structural_analysis)
  runs both and reports the result as a
  [`StructuralAnalysis`](../../api/mercury/struct.StructuralAnalysis.html).

These are the same transforms Modelica-style tools apply before simulation,
and they pair with the [root finders](root-finding.md) for each block.

## Observability and identifiability

[`structural_observability`](../../api/mercury/struct.Function.html#method.structural_observability)
asks which states the selected outputs cannot determine, and
[`structural_identifiability`](../../api/mercury/struct.Function.html#method.structural_identifiability)
asks the same of parameters; [`structural_diagnostics`](../../api/mercury/struct.Function.html#method.structural_diagnostics)
runs both. The [`StructuralReport`](../../api/mercury/struct.StructuralReport.html)
lists inputs no output depends on, the rank deficiency, and the
[`DeficiencyGroup`](../../api/mercury/struct.DeficiencyGroup.html)s of
inputs that can only be determined in combination, and prints with input
names. The analysis uses only the sparsity pattern, so a full structural
rank is necessary but not sufficient: outputs `(x0 + x1, 2 (x0 + x1))` have
a full-rank pattern, yet states `(1, 0)` and `(0, 1)` give the same outputs.
Run it before building an estimator to catch sensors that cannot see a
state, and confirm observability numerically.

## Graph inspection

[`to_dot`](../../api/mercury/struct.Function.html#method.to_dot) and
[`to_html`](../../api/mercury/struct.Function.html#method.to_html) render a
function's operation graph, one node per operation, input element, constant
and output element, as Graphviz DOT or a self-contained HTML viewer, for
seeing what a trace actually recorded.
