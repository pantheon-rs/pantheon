# Vectors, rotations and quaternions

## Fixed-size vectors and matrices

[`linalg`](../../api/atlas/linalg/index.html) re-exports nalgebra's
statically sized types. With `T: Float` everything nalgebra builds from
arithmetic works: `+`, `-`, scalar and matrix `*`, `transpose`, `dot`,
`cross`, `component_mul`, `map` and outer products. They live on the
stack, so nothing allocates.

nalgebra's own `norm`, `normalize` and decompositions need comparisons to
pivot or branch, which a traced scalar cannot do, so they do not compile
for `T: Float`. Use Atlas's [`inner`](../../api/atlas/linalg/fn.inner.html),
[`norm`](../../api/atlas/linalg/fn.norm.html) and
[`normalize`](../../api/atlas/linalg/fn.normalize.html):

```rust
use atlas::Float;
use atlas::linalg::{Vector3, norm, normalize};

/// Unit line-of-sight vector and range from `a` to `b`.
fn line_of_sight<T: Float>(a: &Vector3<T>, b: &Vector3<T>) -> (Vector3<T>, T) {
    let d = b - a;
    (normalize(&d), norm(&d))
}

let (u, range) = line_of_sight(&Vector3::new(1.0, 1.0, 0.0), &Vector3::new(1.0, 4.0, 4.0));
assert_eq!(range, 5.0);
assert_eq!(u, Vector3::new(0.0, 0.6, 0.8));
```

## Solving and decomposing

[`solve`](../../api/atlas/linalg/fn.solve.html),
[`inv`](../../api/atlas/linalg/fn.inv.html),
[`det`](../../api/atlas/linalg/fn.det.html),
[`pinv`](../../api/atlas/linalg/fn.pinv.html) and
[`eig_symmetric`](../../api/atlas/linalg/fn.eig_symmetric.html) are written
against `T: Float` too, but each lane implements them its own way, because
pivoting compares values. With `f64` they pivot or rotate natively on stack
copies, allocation-free: Gaussian elimination with partial pivoting, and
cyclic Jacobi rotations for symmetric eigenvalues. Traced through Mercury,
`solve` and `det` are one CasADi operation each and `eig_symmetric` is a
branch-free closed form up to 3×3, so no pivot is baked into the graph.

```rust
use atlas::Float;
use atlas::linalg::{LinalgError, Matrix3, Vector3, eig_symmetric, solve};

/// Angular acceleration `I⁻¹ τ` and the principal moments of inertia.
fn rigid_body<T: Float>(
    inertia: &Matrix3<T>,
    torque: &Vector3<T>,
) -> Result<(Vector3<T>, Vector3<T>), LinalgError> {
    Ok((solve(inertia, torque)?, eig_symmetric(inertia)?.values))
}

let inertia = Matrix3::new(2.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 1.0, 3.0);
let (alpha, moments) = rigid_body(&inertia, &Vector3::new(2.0, 4.0, 4.0))?;
assert!((alpha - Vector3::new(1.0, 1.0, 1.0)).amax() < 1e-15);
assert!((moments - Vector3::new(2.0, 2.0, 4.0)).amax() < 1e-15);
# Ok::<(), LinalgError>(())
```

Failures are a [`LinalgError`](../../api/atlas/linalg/enum.LinalgError.html):
`Singular` when an `f64` pivot is at most `N · ε · max|A|`, `NotSymmetric`
and `NotFinite` from checks on values known now, and `TooLarge` for a
traced `eig_symmetric` past 3×3. A trace cannot check singularity: a traced
solve evaluated at a singular matrix gives infinities or NaN.

## Conventions

Rotations are active and right-handed: a positive angle turns a vector
counterclockwise about its axis seen from the axis tip. Euler angles are
the aerospace Z-Y-X sequence: yaw about z, then pitch about the new y, then
roll about the newest x. `R = Rz(yaw) Ry(pitch) Rx(roll)` maps body-frame
vectors to the reference frame. Quaternions follow the same conventions.

## Rotation matrices

[`rotation`](../../api/atlas/rotation/index.html) builds rotation matrices
about a coordinate axis, from Euler angles, and in 2-D, and checks one
numerically:

```rust
use core::f64::consts::FRAC_PI_2;
use atlas::linalg::Vector3;
use atlas::rotation::{Axis, is_valid_rotation_matrix, rotation_matrix_3d,
    rotation_matrix_from_euler_angles};

let rz = rotation_matrix_3d(Axis::Z, FRAC_PI_2);
assert!((rz * Vector3::x() - Vector3::y()).amax() < 1e-15);

let body_to_reference = rotation_matrix_from_euler_angles(0.1, -0.2, 2.0);
assert!(is_valid_rotation_matrix(&body_to_reference, 1e-12));
```

`is_valid_rotation_matrix` is `f64` only: a traced matrix has no values to
judge.

## Quaternions

A unit [`Quaternion`](../../api/atlas/quaternion/struct.Quaternion.html)
`(w, x, y, z)` rotates by `q v q*`, the same as its rotation matrix times
`v`; `q` and `-q` are the same rotation. The Hamilton product composes:
`(a * b).rotate(v) == a.rotate(&b.rotate(v))`.

```rust
use core::f64::consts::FRAC_PI_2;
use atlas::linalg::Vector3;
use atlas::quaternion::{Quaternion, slerp};

let yaw = Quaternion::from_euler(0.0, 0.0, FRAC_PI_2);
let pitch = Quaternion::from_axis_angle(&Vector3::y(), -FRAC_PI_2);
let both = yaw * pitch;
let v = Vector3::new(1.0, 0.0, 0.0);
assert!((both.rotate(&v) - yaw.rotate(&pitch.rotate(&v))).amax() < 1e-15);

// Halfway between identity and a 90° yaw is a 45° yaw.
let half = slerp(&Quaternion::identity(), &yaw, 0.5);
assert!((half.to_euler()[2] - FRAC_PI_2 / 2.0).abs() < 1e-15);
```

Conversions: Euler angles, rotation matrices (Shepperd's method), axis and
angle, and rotation vectors, each way. Every one is branch-free on values,
so it traces into one graph valid at every input:

- **From a rotation matrix**, all four Shepperd candidates are computed and
  one is selected with `if_else`; the others have their square-root
  arguments floored so they stay finite.
- **To Euler angles**, pitch comes from `atan2` of its sine and cosine, so
  it stays accurate next to ±90°. At gimbal lock only roll ∓ yaw is
  defined: roll is set to zero and yaw carries the combined angle. Near
  lock, roll and yaw lose about `ε / cos(pitch)` each, as any Euler
  decomposition must. The [`gimbal_lock`](../examples.md#gimbal_lock)
  example measures it.
- **Rotation vectors and `slerp`** switch to Taylor series near zero angle,
  so their values and derivatives stay exact where the general formulas
  divide by the angle.
- **Norms** are scaled by the largest coefficient before squaring, so for
  a nonzero finite quaternion the largest square is 1: nothing overflows, and a
  square that underflows is negligible beside it. `norm`, `normalized` and `inverse` are finite
  whenever the true result is representable and, for the last two, the
  quaternion is nonzero; `norm` of a nonzero quaternion is nonzero.

Conversions assume unit quaternions except where noted; call
`normalized()` on accumulated products.

## Euler sequences

[`euler`](../../api/atlas/euler/index.html) covers all twelve sequences, the
six Tait-Bryan ones (`XYZ` … `ZYX`) and the six proper ones (`XYX` …
`ZYZ`), as an [`EulerSequence`](../../api/atlas/euler/enum.EulerSequence.html)
value. The sequence names intrinsic rotations in order, so `ZYX` angles are
`(yaw, pitch, roll)` and give the same matrix as
`rotation_matrix_from_euler_angles(roll, pitch, yaw)`.

```rust
use atlas::euler::{EulerSequence, dcm_from_euler, euler_from_quaternion, quaternion_from_euler};
use atlas::linalg::Vector3;

// A 3-1-3 orbit orientation: RAAN, inclination, argument of latitude.
let angles = Vector3::new(0.8, 0.9, 2.1);
let q = quaternion_from_euler(EulerSequence::ZXZ, &angles);
assert!((q.to_rotation_matrix() - dcm_from_euler(EulerSequence::ZXZ, &angles)).amax() < 1e-15);
assert!((euler_from_quaternion(EulerSequence::ZXZ, &q) - angles).amax() < 1e-14);
```

The middle angle comes from `atan2` of its sine and cosine for every
sequence, so it is accurate next to the singularities and a matrix element
rounded past 1 cannot give NaN. At gimbal lock the third angle is set to
zero and the first carries the whole rotation. The values are checked
against SciPy's `Rotation` for every sequence.

## Rotation utilities and kinematics

[`rotation`](../../api/atlas/rotation/index.html) also has the cross-product
matrix (`skew`, `unskew`), first-order small-angle matrices, Rodrigues'
formula from an axis and angle or a rotation vector, and back
(`rotation_vector_from_dcm`, `axis_angle_from_dcm`, exact at 0 and π), and
`dcm_rate`/`body_rate_from_dcm_rate` for `Ṙ = R [ω]×`. Composing two
matrices is one product: `dcm_c_from_a = dcm_c_from_b * dcm_b_from_a`, and
the relative rotation of two attitudes is `dcm_ref_from_b.transpose() *
dcm_ref_from_a`.

On quaternions, `Quaternion::exp` and `log` map between unit quaternions
and half rotation vectors; `q.rate(&ω)` is `q̇ = ½ q ⊗ (0, ω)` and
`q.body_rate(&q̇)` inverts it; `attitude_error(&q, &q_desired)` is the
body-frame rotation vector from `q` to the target, exact at any angle; and
`squad` with `squad_control_point` interpolates a chain of attitudes with
continuous angular velocity.

```rust
use atlas::linalg::Vector3;
use atlas::quaternion::{Quaternion, attitude_error};

let q = Quaternion::from_euler(0.1, 0.2, 0.3);
let omega_body = Vector3::new(0.0, 0.0, 0.5);
// One step of q̇ along the exact flow: q ⊗ exp(ω dt / 2).
let dt = 0.01;
let next = q * Quaternion::exp(&(omega_body * (dt / 2.0)));
assert!((attitude_error(&q, &next) - omega_body * dt).amax() < 1e-15);
```

## Matrix exponential

[`expm`](../../api/atlas/linalg/fn.expm.html) is Higham's scaling and
squaring with a degree-13 Padé approximant, accurate to a few `ε`. The
number of squarings depends on `‖A‖₁`, which a trace does not know, so
traced code calls `expm_with_squarings` with a count from
`expm_squarings(bound)` for a bound on the norm over the inputs it will
see; with the same count both lanes compute the same thing.
