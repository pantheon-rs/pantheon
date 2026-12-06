//! Rotation matrices and Euler angles, written once over [`Scalar`].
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
//! use std::f64::consts::FRAC_PI_2;
//! use mercury::linalg::Vector3;
//! use mercury::rotation::{Axis, rotation_matrix_3d};
//!
//! let r = rotation_matrix_3d(Axis::Z, FRAC_PI_2);
//! let y = r * Vector3::x();
//! assert!((y - Vector3::y()).amax() < 1e-15);
//! ```

use crate::Scalar;
use crate::dense::Lu;
use crate::linalg::{Matrix2, Matrix3, SMatrix};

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

/// The 2-D rotation by `angle`: `[[cos, -sin], [sin, cos]]`.
pub fn rotation_matrix_2d<T: Scalar>(angle: T) -> Matrix2<T> {
    let (s, c) = (angle.sin(), angle.cos());
    Matrix2::new(c, -s, s, c)
}

/// The 3-D rotation by `angle` about a coordinate axis.
pub fn rotation_matrix_3d<T: Scalar>(axis: Axis, angle: T) -> Matrix3<T> {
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
pub fn rotation_matrix_from_euler_angles<T: Scalar>(roll: T, pitch: T, yaw: T) -> Matrix3<T> {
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
    let determinant = Lu::new(m.as_slice().to_vec(), N).map_or(0.0, |lu| lu.determinant());
    orthogonality < tol && determinant > 0.0 && (determinant - 1.0).abs() < tol
}
