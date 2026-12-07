//! Rotation matrices and Euler angles, written once over [`Float`].
//!
//! Conventions, shared with [`Quaternion`](crate::quaternion::Quaternion):
//! rotations are active and right-handed, so a positive angle turns a
//! vector counterclockwise about its axis when viewed from the axis tip.
//! Euler angles are the aerospace Z-Y-X (yaw, pitch, roll) sequence: yaw
//! about z, then pitch about the new y, then roll about the newest x. The
//! resulting matrix `R = Rz(yaw) Ry(pitch) Rx(roll)` maps body-frame vectors
//! to the reference frame.
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use atlas::linalg::Vector3;
//! use atlas::rotation::{Axis, rotation_matrix_3d};
//!
//! let r = rotation_matrix_3d(Axis::Z, FRAC_PI_2);
//! let y = r * Vector3::x();
//! assert!((y - Vector3::y()).amax() < 1e-15);
//! ```

use crate::linalg::{Matrix2, Matrix3, SMatrix, Vector3, normalize};
use crate::quaternion::Quaternion;
use crate::{Float, if_else, lt};

/// Below this squared angle, [`dcm_from_rotation_vector`] uses the Taylor
/// series of its coefficients, whose next term is below `f64` precision.
const SMALL_ANGLE_SQUARED: f64 = 1e-8;

/// A coordinate axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The first axis.
    X,
    /// The second axis.
    Y,
    /// The third axis.
    Z,
}

impl Axis {
    /// The axis as an index: 0, 1 or 2.
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// The 2-D rotation by `angle`: `[[cos, -sin], [sin, cos]]`.
pub fn rotation_matrix_2d<T: Float>(angle: T) -> Matrix2<T> {
    let (s, c) = (angle.sin(), angle.cos());
    Matrix2::new(c, -s, s, c)
}

/// The 3-D rotation by `angle` about a coordinate axis.
pub fn rotation_matrix_3d<T: Float>(axis: Axis, angle: T) -> Matrix3<T> {
    let (s, c) = (angle.sin(), angle.cos());
    let (o, z) = (T::one(), T::zero());
    match axis {
        Axis::X => Matrix3::new(o, z, z, z, c, -s, z, s, c),
        Axis::Y => Matrix3::new(c, z, s, z, o, z, -s, z, c),
        Axis::Z => Matrix3::new(c, -s, z, s, c, z, z, z, o),
    }
}

/// The body-to-reference rotation `Rz(yaw) Ry(pitch) Rx(roll)` for Z-Y-X
/// Euler angles; see the [module](self) conventions.
pub fn rotation_matrix_from_euler_angles<T: Float>(roll: T, pitch: T, yaw: T) -> Matrix3<T> {
    let (sr, cr) = (roll.sin(), roll.cos());
    let (sp, cp) = (pitch.sin(), pitch.cos());
    let (sy, cy) = (yaw.sin(), yaw.cos());
    Matrix3::new(
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        -sp,
        cp * sr,
        cp * cr,
    )
}

/// Whether `m` is a rotation: orthogonal, `‖mᵀm - I‖_F < tol`, with a
/// positive determinant within `tol` of 1. Reflections never are, whatever
/// the tolerance, and neither are non-finite entries.
///
/// Numeric only: a traced matrix has no values to judge. Check a traced
/// model's matrices after evaluating them.
pub fn is_valid_rotation_matrix<const N: usize>(m: &SMatrix<f64, N, N>, tol: f64) -> bool {
    let orthogonality = (m.transpose() * m - SMatrix::<f64, N, N>::identity()).norm();
    let determinant = super::dense::determinant(m);
    orthogonality < tol && determinant > 0.0 && (determinant - 1.0).abs() < tol
}

/// The skew-symmetric cross-product matrix `[v]×`, with `[v]× w = v × w`.
pub fn skew<T: Float>(v: &Vector3<T>) -> Matrix3<T> {
    let z = T::zero();
    Matrix3::new(z, -v[2], v[1], v[2], z, -v[0], -v[1], v[0], z)
}

/// The vector of a skew-symmetric matrix, the inverse of [`skew`]:
/// `(m₂₁, m₀₂, m₁₀)`. Only those three elements are read.
pub fn unskew<T: Float>(m: &Matrix3<T>) -> Vector3<T> {
    Vector3::new(m[(2, 1)], m[(0, 2)], m[(1, 0)])
}

/// The first-order rotation `I + [θ]×` of a small rotation vector `θ`.
/// Not orthogonal: its error is `O(|θ|²)`.
pub fn dcm_from_small_angle<T: Float>(theta: &Vector3<T>) -> Matrix3<T> {
    Matrix3::identity() + skew(theta)
}

/// The small rotation vector of a near-identity matrix, the
/// antisymmetric part `unskew((m - mᵀ) / 2)`. Exact for [`dcm_from_small_angle`],
/// and `sin(θ)` times the axis for a true rotation by `θ`.
pub fn small_angle_from_dcm<T: Float>(m: &Matrix3<T>) -> Vector3<T> {
    unskew(&(m - m.transpose())) * T::from(0.5)
}

/// The rotation by `angle` about `axis`, which need not be unit length,
/// by Rodrigues' formula `I + sin θ [k]× + (1 - cos θ) [k]×²`. A zero axis
/// gives NaN, as [`normalize`] does.
pub fn dcm_from_axis_angle<T: Float>(axis: &Vector3<T>, angle: T) -> Matrix3<T> {
    let k = skew(&normalize(axis));
    Matrix3::identity() + k * angle.sin() + k * k * (T::one() - angle.cos())
}

/// The rotation by `|v|` about `v`.
///
/// It is `I + A [v]× + B [v]×²` with `A = sin θ / θ`
/// and `B = (1 - cos θ) / θ²`. Below `θ ≈ 1e-4` both use their Taylor series,
/// so the value and its derivatives are exact at the zero vector.
pub fn dcm_from_rotation_vector<T: Float>(v: &Vector3<T>) -> Matrix3<T> {
    let angle_squared = v.dot(v);
    let floor = T::from(SMALL_ANGLE_SQUARED);
    let small = lt(angle_squared, floor);
    let angle = angle_squared.max(floor).sqrt();
    let a = if_else(small, T::one() - angle_squared / 6.0, angle.sin() / angle);
    let b = if_else(
        small,
        T::from(0.5) - angle_squared / 24.0,
        (T::one() - angle.cos()) / (angle * angle),
    );
    let k = skew(v);
    Matrix3::identity() + k * a + k * k * b
}

/// The rotation vector of rotation matrix `m`: its axis times its angle.
///
/// The angle is in `[0, π]`. Through the quaternion ([`Quaternion::from_rotation_matrix`]),
/// so it is accurate and finite at every angle, 0 and π included; at π
/// either of the two opposite vectors may come back.
pub fn rotation_vector_from_dcm<T: Float>(m: &Matrix3<T>) -> Vector3<T> {
    Quaternion::from_rotation_matrix(m).to_rotation_vector()
}

/// The unit axis and angle, in `[0, π]`, of rotation matrix `m`. The axis
/// of the identity is not defined; it comes back as `z`, with angle 0.
pub fn axis_angle_from_dcm<T: Float>(m: &Matrix3<T>) -> (Vector3<T>, T) {
    let v = rotation_vector_from_dcm(m);
    let angle_squared = v.dot(&v);
    // Below this the angle is zero to f64 precision, as an axis-angle input.
    let none = lt(angle_squared, T::from(1e-300));
    let angle = angle_squared.max(T::from(1e-300)).sqrt();
    let axis = Vector3::new(
        if_else(none, T::zero(), v[0] / angle),
        if_else(none, T::zero(), v[1] / angle),
        if_else(none, T::one(), v[2] / angle),
    );
    (axis, if_else(none, T::zero(), angle))
}

/// The time derivative `Ṙ = R [ω]×` of a body-to-reference rotation `r`
/// turning at body rate `omega_body`.
pub fn dcm_rate<T: Float>(r: &Matrix3<T>, omega_body: &Vector3<T>) -> Matrix3<T> {
    r * skew(omega_body)
}

/// The body rate of a body-to-reference rotation `r` changing at
/// `r_dot`: `unskew(Rᵀ Ṙ)`, the inverse of [`dcm_rate`].
pub fn body_rate_from_dcm_rate<T: Float>(r: &Matrix3<T>, r_dot: &Matrix3<T>) -> Vector3<T> {
    unskew(&(r.transpose() * r_dot))
}
