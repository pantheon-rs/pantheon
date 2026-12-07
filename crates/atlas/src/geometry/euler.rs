//! Euler angles in all twelve sequences, written once over [`Float`].
//!
//! A sequence names the axes of three intrinsic rotations in order: `ZYX`
//! is a rotation about z by the first angle, then about the new y by the
//! second, then about the newest x by the third. Its matrix is
//! `R = R_z(e₁) R_y(e₂) R_x(e₃)`, which maps vectors from the rotated
//! (body) frame to the reference frame, as
//! [`rotation_matrix_3d`](crate::rotation::rotation_matrix_3d) and
//! [`Quaternion`] do. `ZYX` angles `(yaw, pitch, roll)` are the aerospace
//! convention of [`rotation_matrix_from_euler_angles`], which takes them
//! in the order `(roll, pitch, yaw)`.
//!
//! Six sequences use three distinct axes (Tait-Bryan: `XYZ`, `XZY`, `YXZ`,
//! `YZX`, `ZXY`, `ZYX`) and six repeat the first axis (proper Euler: `XYX`,
//! `XZX`, `YXY`, `YZY`, `ZXZ`, `ZYZ`).
//!
//! ```
//! use atlas::euler::{EulerSequence, dcm_from_euler, euler_from_dcm};
//! use atlas::linalg::Vector3;
//!
//! // Precession, nutation and spin of a classical ZXZ sequence.
//! let angles = Vector3::new(0.3, 1.1, -0.7);
//! let r = dcm_from_euler(EulerSequence::ZXZ, &angles);
//! let back = euler_from_dcm(EulerSequence::ZXZ, &r);
//! assert!((back - angles).amax() < 1e-14);
//! ```
//!
//! # Recovering angles
//!
//! [`euler_from_dcm`] returns the first and third angles in `[-π, π]` and
//! the second in `[-π/2, π/2]` for Tait-Bryan sequences, `[0, π]` for
//! proper ones. The second angle is an `atan2` of its sine and cosine, both
//! read from the matrix, so it stays accurate where `asin` or `acos` of one
//! element would lose half the digits, and a matrix element rounded past 1
//! cannot give NaN.
//!
//! At gimbal lock (the second angle at ±π/2 for Tait-Bryan, 0 or π for
//! proper Euler) only a sum or difference of the first and third angles is
//! defined. Below a cosine (or sine) of about `1.5e-8` the third angle is
//! set to 0 and the first carries the whole rotation, read from elements
//! that stay exact at lock. Every branch is computed and one is selected
//! with [`if_else`], so the conversion traces.
//!
//! [`rotation_matrix_from_euler_angles`]: crate::rotation::rotation_matrix_from_euler_angles

use crate::linalg::{Matrix3, Vector3};
use crate::quaternion::Quaternion;
use crate::rotation::{Axis, rotation_matrix_3d};
use crate::{Float, if_else, lt};

/// Below this, the cosine (Tait-Bryan) or sine (proper Euler) of the
/// second angle counts as gimbal lock; as in
/// [`Quaternion::to_euler`], near `sqrt(ε)` it balances the error of the
/// general formula against that of the locked one.
const GIMBAL_LOCK: f64 = 1.5e-8;

/// The twelve Euler sequences, named by their axes in rotation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EulerSequence {
    /// x, then y, then z.
    XYZ,
    /// x, then z, then y.
    XZY,
    /// y, then x, then z.
    YXZ,
    /// y, then z, then x.
    YZX,
    /// z, then x, then y.
    ZXY,
    /// z, then y, then x: yaw, pitch, roll, the aerospace convention.
    ZYX,
    /// x, then y, then x.
    XYX,
    /// x, then z, then x.
    XZX,
    /// y, then x, then y.
    YXY,
    /// y, then z, then y.
    YZY,
    /// z, then x, then z: precession, nutation, spin.
    ZXZ,
    /// z, then y, then z.
    ZYZ,
}

impl EulerSequence {
    /// Every sequence: the six Tait-Bryan ones, then the six proper ones.
    pub const ALL: [Self; 12] = [
        Self::XYZ,
        Self::XZY,
        Self::YXZ,
        Self::YZX,
        Self::ZXY,
        Self::ZYX,
        Self::XYX,
        Self::XZX,
        Self::YXY,
        Self::YZY,
        Self::ZXZ,
        Self::ZYZ,
    ];

    /// The three rotation axes, in order.
    pub const fn axes(self) -> [Axis; 3] {
        use Axis::{X, Y, Z};
        match self {
            Self::XYZ => [X, Y, Z],
            Self::XZY => [X, Z, Y],
            Self::YXZ => [Y, X, Z],
            Self::YZX => [Y, Z, X],
            Self::ZXY => [Z, X, Y],
            Self::ZYX => [Z, Y, X],
            Self::XYX => [X, Y, X],
            Self::XZX => [X, Z, X],
            Self::YXY => [Y, X, Y],
            Self::YZY => [Y, Z, Y],
            Self::ZXZ => [Z, X, Z],
            Self::ZYZ => [Z, Y, Z],
        }
    }

    /// Whether the third axis repeats the first (proper Euler), rather
    /// than all three being distinct (Tait-Bryan).
    pub const fn is_proper(self) -> bool {
        matches!(
            self,
            Self::XYX | Self::XZX | Self::YXY | Self::YZY | Self::ZXZ | Self::ZYZ
        )
    }

    /// The axes as indices `(i, j, k)`: the first two rotation axes and
    /// the remaining one, with the sign `+1` when `(i, j, k)` is a cyclic
    /// order of `(0, 1, 2)` and `-1` otherwise.
    const fn frame(self) -> (usize, usize, usize, f64) {
        let [first, second, _] = self.axes();
        let i = first.index();
        let j = second.index();
        let k = 3 - i - j;
        let sign = if (i + 1) % 3 == j { 1.0 } else { -1.0 };
        (i, j, k, sign)
    }
}

/// The matrix `R = R_a(e₁) R_b(e₂) R_c(e₃)` of `angles = (e₁, e₂, e₃)` about
/// the axes `(a, b, c)` of `sequence`: it maps body-frame vectors to the
/// reference frame.
pub fn dcm_from_euler<T: Float>(sequence: EulerSequence, angles: &Vector3<T>) -> Matrix3<T> {
    let [a, b, c] = sequence.axes();
    rotation_matrix_3d(a, angles[0])
        * rotation_matrix_3d(b, angles[1])
        * rotation_matrix_3d(c, angles[2])
}

/// The unit quaternion of `angles` in `sequence`: the Hamilton product of
/// the three axis rotations, `q_a(e₁) q_b(e₂) q_c(e₃)`.
pub fn quaternion_from_euler<T: Float>(
    sequence: EulerSequence,
    angles: &Vector3<T>,
) -> Quaternion<T> {
    let [a, b, c] = sequence.axes();
    axis_quaternion(a, angles[0]) * axis_quaternion(b, angles[1]) * axis_quaternion(c, angles[2])
}

/// The rotation by `angle` about a coordinate axis.
fn axis_quaternion<T: Float>(axis: Axis, angle: T) -> Quaternion<T> {
    let (s, c) = ((angle * 0.5).sin(), (angle * 0.5).cos());
    let z = T::zero();
    match axis {
        Axis::X => Quaternion::new(c, s, z, z),
        Axis::Y => Quaternion::new(c, z, s, z),
        Axis::Z => Quaternion::new(c, z, z, s),
    }
}

/// The angles `(e₁, e₂, e₃)` of rotation matrix `r` in `sequence`; see the
/// [module](self) for their ranges and gimbal lock.
#[allow(clippy::many_single_char_names)] // i, j, k as in the formulas.
pub fn euler_from_dcm<T: Float>(sequence: EulerSequence, r: &Matrix3<T>) -> Vector3<T> {
    let (i, j, k, sign) = sequence.frame();
    // `get` rather than indexing: the indices come from a runtime value,
    // and a lookup that cannot fail leaves no panic path (`no-panic`).
    let e = |row: usize, col: usize| r.get((row, col)).copied().unwrap_or_else(T::zero);
    // At lock the third angle is 0, so R = R_i(e₁) R_j(e₂) and its column
    // j is R_i(e₁) e_j = cos(e₁) e_j + sign · sin(e₁) e_k, whatever e₂ is.
    let locked_first = (e(k, j) * sign).atan2(e(j, j));
    if sequence.is_proper() {
        // R_ii = cos e₂; row i and column i hold sin e₂ times the cosine
        // and sine of e₃ and e₁.
        let sin_second = finite_hypot(e(i, j), e(i, k));
        let second = sin_second.atan2(e(i, i));
        let locked = lt(sin_second, T::from(GIMBAL_LOCK));
        Vector3::new(
            if_else(
                locked,
                locked_first,
                unlocked_atan2(locked, e(j, i), -(e(k, i) * sign)),
            ),
            second,
            if_else(
                locked,
                T::zero(),
                unlocked_atan2(locked, e(i, j), e(i, k) * sign),
            ),
        )
    } else {
        // R_ik = sign · sin e₂; row i holds cos e₂ times the cosine and
        // sine of e₃, column k those of e₁.
        let cos_second = finite_hypot(e(i, i), e(i, j));
        let second = (e(i, k) * sign).atan2(cos_second);
        let locked = lt(cos_second, T::from(GIMBAL_LOCK));
        Vector3::new(
            if_else(
                locked,
                locked_first,
                unlocked_atan2(locked, -(e(j, k) * sign), e(k, k)),
            ),
            second,
            if_else(
                locked,
                T::zero(),
                unlocked_atan2(locked, -(e(i, j) * sign), e(i, i)),
            ),
        )
    }
}

/// `sqrt(a² + b²)`, floored at `1e-150` so its derivative is finite (0)
/// where both are 0, which is exactly gimbal lock. The floor is far below
/// [`GIMBAL_LOCK`], so it changes no angle.
fn finite_hypot<T: Float>(a: T, b: T) -> T {
    (a * a + b * b).max(T::from(1e-300)).sqrt()
}

/// `atan2(y, x)` away from lock; at lock, where `y` and `x` are both 0
/// and the result is not used, a stand-in `atan2(0, 1)` keeps the arm's
/// derivative finite, as [`if_else`] requires.
fn unlocked_atan2<T: Float>(locked: T, y: T, x: T) -> T {
    if_else(locked, T::zero(), y).atan2(if_else(locked, T::one(), x))
}

/// The angles `(e₁, e₂, e₃)` of unit quaternion `q` in `sequence`, through
/// its rotation matrix; see [`euler_from_dcm`].
pub fn euler_from_quaternion<T: Float>(sequence: EulerSequence, q: &Quaternion<T>) -> Vector3<T> {
    euler_from_dcm(sequence, &q.to_rotation_matrix())
}
