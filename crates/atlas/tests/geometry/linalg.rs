//! The norms written over `Real`, and nalgebra's arithmetic on fixed-size
//! types through the `Real` bound alone.

use atlas::Real;
use atlas::linalg::{Matrix2, Matrix3, Vector3, inner, norm, normalize};

use super::{MaxError, close};

/// A rigid-body velocity written only against `T: Real`: `R (v + ω × r)`.
fn point_velocity<T: Real>(
    rotation: &Matrix3<T>,
    v: &Vector3<T>,
    omega: &Vector3<T>,
    r: &Vector3<T>,
) -> Vector3<T> {
    rotation * (v + omega.cross(r))
}

#[test]
fn inner_is_the_dot_and_frobenius_product() {
    let (a, b) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(-4.0, 0.5, 2.0));
    assert_eq!(inner(&a, &b), a.dot(&b));
    let m = Matrix2::new(1.0, 2.0, 3.0, 4.0);
    assert_eq!(inner(&m, &m), 30.0);
}

#[test]
fn norm_and_normalize_match_the_definitions() {
    let v = Vector3::new(3.0, 4.0, 12.0);
    assert_eq!(norm(&v), 13.0);
    let u = normalize(&v);
    assert!((u - Vector3::new(3.0, 4.0, 12.0) / 13.0).err() < 1e-16);
    close(norm(&u), 1.0, 1e-16);
    // Frobenius norm of a matrix.
    assert_eq!(norm(&Matrix2::new(1.0, 2.0, 2.0, 4.0)), 5.0);
}

#[test]
fn norms_of_tiny_and_huge_vectors_are_scaled() {
    // Unscaled, the squares underflow to 0 or overflow to infinity.
    for scale in [1e-200, 1e200, f64::from_bits(1)] {
        let v = Vector3::new(3.0, 4.0, 12.0) * scale;
        close(norm(&v), 13.0 * scale, 1e-15 * 13.0 * scale);
        let u = normalize(&v);
        assert!(
            (u - Vector3::new(3.0, 4.0, 12.0) / 13.0).amax() < 1e-15,
            "{scale:e}: {u:?}"
        );
    }
    let big = Vector3::new(f64::MAX, f64::MAX, 0.0);
    assert!(norm(&big).is_infinite(), "the true norm is beyond f64");
    let u = normalize(&big);
    close(u[0], core::f64::consts::FRAC_1_SQRT_2, f64::EPSILON);
    assert_eq!(norm(&Vector3::<f64>::zeros()), 0.0);
}

#[test]
fn normalizing_zero_gives_nan_not_a_panic() {
    let u = normalize(&Vector3::<f64>::zeros());
    assert!(u.iter().all(|x| x.is_nan()));
}

#[test]
fn generic_code_uses_nalgebra_arithmetic() {
    let spin = Vector3::new(0.0, 0.0, 2.0);
    let v = point_velocity(&Matrix3::identity(), &Vector3::x(), &spin, &Vector3::x());
    assert_eq!(v, Vector3::new(1.0, 2.0, 0.0));
}
