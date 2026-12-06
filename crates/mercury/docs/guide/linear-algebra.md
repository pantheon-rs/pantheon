# Linear algebra and rotations

Mercury has two kinds of linear algebra, for two jobs:

- **Model code** uses small fixed-size vectors and matrices from
  [nalgebra](https://nalgebra.rs) over `T: Scalar`, re-exported in
  [`linalg`](../../api/mercury/linalg/index.html). Their storage is on the
  stack, so arithmetic on them never allocates on the `f64` lane (only the
  general `eig` uses heap workspace), and they trace like any other
  arithmetic.
  Rotations and quaternions build on them.
- **Numeric setup and solvers** use [`linsolve`](../../api/mercury/linsolve/index.html)
  for large dense or sparse `f64` systems on [faer](https://docs.rs/faer).
  These are not generic and cannot appear in traced code.

## Fixed-size types in model code

`Vector3<T>`, `Matrix3<T>`, `SMatrix<T, R, C>` and friends work with
`T: Scalar`: addition, products, `transpose`, `dot`, `cross`,
`component_mul`, `map` and outer products all run on both lanes, with the
same operations in the same order, so the native and traced results agree
bit for bit.

nalgebra's own `norm`, `normalize`, `lu`, `try_inverse` and decompositions
need value comparisons to pivot, so they do not compile for `T: Scalar` (a
pivot chosen while tracing would be wrong at other inputs). Use these
instead; all but `norm_with` and `eig` come from the flight-safe
[`atlas::linalg`](../../api/atlas/linalg/index.html), so flight code calls
the same functions:

| Function | Notes |
| --- | --- |
| [`norm`](../../api/mercury/linalg/fn.norm.html), [`normalize`](../../api/mercury/linalg/fn.normalize.html), [`inner`](../../api/mercury/linalg/fn.inner.html) | Euclidean norm, unit vector, inner product |
| [`norm_with`](../../api/mercury/linalg/fn.norm_with.html) | 1, 2, ∞ and Frobenius norms by [`NormType`](../../api/mercury/linalg/enum.NormType.html) |
| [`solve`](../../api/mercury/linalg/fn.solve.html), [`inv`](../../api/mercury/linalg/fn.inv.html), [`det`](../../api/mercury/linalg/fn.det.html), [`pinv`](../../api/mercury/linalg/fn.pinv.html) | `f64` factors with partial pivoting; `Sym` emits one CasADi operation |
| [`eig_symmetric`](../../api/mercury/linalg/fn.eig_symmetric.html) | Jacobi rotations for `f64`; closed forms for traced symmetric 1×1 to 3×3 |
| [`eig`](../../api/mercury/linalg/fn.eig.html) | General square matrices with a real spectrum; `f64` only |
| [`from_column_major`](../../api/mercury/linalg/fn.from_column_major.html), [`Matrix::to_smatrix`](../../api/mercury/struct.Matrix.html#method.to_smatrix) | Moving between `Function` arguments and fixed-size types |

```rust
use mercury::linalg::{Matrix2, Vector2, det, solve};

let a = Matrix2::new(2.0, 1.0, 1.0, 3.0);
let x = solve(&a, &Vector2::new(3.0, 5.0))?;
assert!((x - Vector2::new(0.8, 1.4)).amax() < 1e-15);
assert!((det(&a) - 5.0).abs() < 1e-15);
# Ok::<(), mercury::Error>(())
```

`solve`, `inv` and `pinv` are the one place the lanes differ by design:
on a singular (for `pinv`, rank-deficient) matrix `f64` returns
[`LinalgError::Singular`](../../api/atlas/linalg/enum.LinalgError.html),
while the traced operation evaluates to non-finite values. `det` returns a
value on both lanes, zero for an exactly singular native matrix. The lanes agree to rounding rather than bit for
bit. The details are in
[Fixed-size vectors and matrices](../architecture.md#fixed-size-vectors-and-matrices-solverslinalgrs).

## Rotations and Euler angles

[`rotation`](../../api/mercury/rotation/index.html) holds rotation matrices
with one set of conventions shared by the quaternions: rotations are active
and right-handed, and Euler angles are the aerospace Z-Y-X (yaw, pitch,
roll) sequence, giving `R = Rz(yaw) Ry(pitch) Rx(roll)`, which maps
body-frame vectors to the reference frame.

- [`rotation_matrix_2d`](../../api/mercury/rotation/fn.rotation_matrix_2d.html)
  and [`rotation_matrix_3d`](../../api/mercury/rotation/fn.rotation_matrix_3d.html)
  about an [`Axis`](../../api/mercury/rotation/enum.Axis.html).
- [`rotation_matrix_from_euler_angles`](../../api/mercury/rotation/fn.rotation_matrix_from_euler_angles.html).
- [`is_valid_rotation_matrix`](../../api/mercury/rotation/fn.is_valid_rotation_matrix.html)
  for checks on `f64` results.

## Quaternions

[`Quaternion`](../../api/mercury/quaternion/struct.Quaternion.html) is a
unit quaternion `(w, x, y, z)` written once over `Scalar`. Every operation is
branch-free, so it traces into one graph valid at every input, including
[`from_rotation_matrix`](../../api/mercury/quaternion/struct.Quaternion.html#method.from_rotation_matrix)
and [`slerp`](../../api/mercury/quaternion/fn.slerp.html), whose usual
implementations branch.

```rust
use mercury::quaternion::Quaternion;
use mercury::rotation::rotation_matrix_from_euler_angles;

let (roll, pitch, yaw) = (0.1, -0.4, 2.0);
let q = Quaternion::from_euler(roll, pitch, yaw);
let r = rotation_matrix_from_euler_angles(roll, pitch, yaw);
assert!((q.to_rotation_matrix() - r).amax() < 1e-14);
```

Products of quaternions drift off the unit sphere; call
[`normalized`](../../api/mercury/quaternion/struct.Quaternion.html#method.normalized)
on accumulated attitudes.

## Large numeric systems

[`linsolve`](../../api/mercury/linsolve/index.html) solves `A x = b` for
`f64` systems too large for fixed-size types, with the backend chosen by a
[`LinearSolvePolicy`](../../api/mercury/linsolve/enum.LinearSolvePolicy.html):

| Policy | Backends | Use for |
| --- | --- | --- |
| `Dense` | LU, column-pivoted QR (least squares when tall), Cholesky, `LDLᵀ` | Moderate dense systems |
| `SparseDirect` | faer's sparse LU, QR, Cholesky on a [`SparseMatrix`](../../api/mercury/linsolve/struct.SparseMatrix.html) | Large sparse systems, without densifying |
| `Iterative` | BiCGSTAB, restarted GMRES, optional Jacobi preconditioner | Very large assembled systems where a factorization is too costly |

[`solve_dense`](../../api/mercury/linsolve/fn.solve_dense.html) takes a
[`Matrix`](../../api/mercury/struct.Matrix.html);
[`solve_sparse`](../../api/mercury/linsolve/fn.solve_sparse.html) takes a
`SparseMatrix` in Mercury's compressed-column layout, the same layout as
[`Sparsity`](../../api/mercury/struct.Sparsity.html). Inside traced code,
use `linalg::solve` instead.

## Examples

`kinematics` simulates a rigid body with fixed-size types and traces the same
code for sensitivities:

```rust,ignore
{{#include ../../examples/kinematics.rs}}
```

`aircraft_attitudes` uses Euler angles, rotation matrices and quaternions
together; see [Examples](../examples.md).
