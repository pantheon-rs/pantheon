//! Integration tests: linear algebra, rotation matrices and quaternions on
//! `f64`. Mercury's tests check that the traced lane agrees, derivatives
//! included.
//!
//! One test binary per source category, as in Mercury: every file here is a
//! module of this `main.rs`, and the helpers below are shared.

#![allow(clippy::float_cmp)] // Exact values at exactly representable points are the property under test.
#![allow(clippy::many_single_char_names)] // Short math names mirror the formulas.

mod euler;
mod linalg;
mod quaternion;
mod rotation;
mod scipy_reference;

use std::f64::consts::{FRAC_PI_2, PI};

use atlas::linalg::{Matrix3, SMatrix};
use atlas::quaternion::Quaternion;

/// `a` within `tol` of `b`.
pub(crate) fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

/// The largest absolute element, infinite if any is NaN (nalgebra's
/// `amax` skips NaN).
pub(crate) trait MaxError {
    fn err(&self) -> f64;
}

impl<const R: usize, const C: usize> MaxError for SMatrix<f64, R, C> {
    fn err(&self) -> f64 {
        self.iter().fold(0.0, |e, x| {
            if x.is_nan() {
                f64::INFINITY
            } else {
                e.max(x.abs())
            }
        })
    }
}

/// Every element of `a` within `tol` of `b`'s.
pub(crate) fn close_m(a: &Matrix3<f64>, b: &Matrix3<f64>, tol: f64) {
    assert!((a - b).err() <= tol, "{a} vs {b} (tol {tol})");
}

/// Whether `a` and `b` are the same rotation: equal up to sign.
pub(crate) fn same_rotation(a: &Quaternion<f64>, b: &Quaternion<f64>, tol: f64) {
    let (a, b) = (a.coeffs(), b.coeffs());
    let err = (a - b).err().min((a + b).err());
    assert!(err <= tol, "{a} vs ±{b} (err {err:e}, tol {tol})");
}

/// Deterministic Euler angles with |pitch| below π/2 - 0.05.
pub(crate) fn attitudes(count: usize) -> Vec<[f64; 3]> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(state >> 43).unwrap();
        f64::from(bits) / f64::from(1_u32 << 21) * 2.0 - 1.0
    };
    (0..count)
        .map(|_| [PI * next(), (FRAC_PI_2 - 0.05) * next(), PI * next()])
        .collect()
}
