//! Euler angles in all twelve sequences, against `SciPy`'s `Rotation`
//! (`scipy_reference.rs`), round trips over a grid that includes gimbal
//! lock, and the cases of the C++ Vulcan's `tests/rotations/`.

use std::f64::consts::{FRAC_PI_2, PI};

use atlas::Float;
use atlas::euler::{
    EulerSequence, dcm_from_euler, euler_from_dcm, euler_from_quaternion, quaternion_from_euler,
};
use atlas::linalg::{Matrix3, Vector3};
use atlas::quaternion::Quaternion;
use atlas::rotation::{Axis, is_valid_rotation_matrix, rotation_matrix_from_euler_angles};

use super::scipy_reference::EULER;
use super::{close, close_m, same_rotation};

fn sequence(name: &str) -> EulerSequence {
    EulerSequence::ALL
        .into_iter()
        .find(|s| format!("{s:?}") == name)
        .expect("a sequence name")
}

#[test]
fn axes_and_kinds() {
    assert_eq!(EulerSequence::ZYX.axes(), [Axis::Z, Axis::Y, Axis::X]);
    assert_eq!(EulerSequence::ZXZ.axes(), [Axis::Z, Axis::X, Axis::Z]);
    for s in EulerSequence::ALL {
        let [a, b, c] = s.axes();
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_eq!(s.is_proper(), a == c, "{s:?}");
    }
    assert_eq!(
        EulerSequence::ALL.iter().filter(|s| s.is_proper()).count(),
        6
    );
}

#[test]
fn matrices_and_quaternions_match_scipy() {
    for &(name, angles, matrix, quaternion) in EULER {
        let s = sequence(name);
        let angles = Vector3::from(angles);
        let expected = Matrix3::from_row_slice(&matrix);
        close_m(&dcm_from_euler(s, &angles), &expected, 1e-15);
        let [w, x, y, z] = quaternion;
        same_rotation(
            &quaternion_from_euler(s, &angles),
            &Quaternion::new(w, x, y, z),
            1e-15,
        );
    }
}

#[test]
fn angles_from_scipy_matrices_round_trip() {
    // The fixture angles are inside each sequence's principal range, so
    // they come back exactly, not just as the same rotation.
    for &(name, angles, matrix, quaternion) in EULER {
        let s = sequence(name);
        let r = Matrix3::from_row_slice(&matrix);
        let got = euler_from_dcm(s, &r);
        let in_range =
            s.is_proper() && angles[1] > 0.0 || !s.is_proper() && angles[1].abs() < FRAC_PI_2;
        if in_range {
            assert!(
                (got - Vector3::from(angles)).amax() < 1e-14,
                "{name} {got:?} {angles:?}"
            );
        }
        close_m(&dcm_from_euler(s, &got), &r, 1e-15);
        let [w, x, y, z] = quaternion;
        let from_q = euler_from_quaternion(s, &Quaternion::new(w, x, y, z));
        close_m(&dcm_from_euler(s, &from_q), &r, 1e-15);
    }
}

#[test]
fn zyx_agrees_with_the_aerospace_convention() {
    for [roll, pitch, yaw] in super::attitudes(50) {
        let e = Vector3::new(yaw, pitch, roll);
        close_m(
            &dcm_from_euler(EulerSequence::ZYX, &e),
            &rotation_matrix_from_euler_angles(roll, pitch, yaw),
            1e-15,
        );
        same_rotation(
            &quaternion_from_euler(EulerSequence::ZYX, &e),
            &Quaternion::from_euler(roll, pitch, yaw),
            1e-15,
        );
        let q = Quaternion::from_euler(roll, pitch, yaw).to_euler();
        let got = euler_from_dcm(
            EulerSequence::ZYX,
            &rotation_matrix_from_euler_angles(roll, pitch, yaw),
        );
        assert!((got - Vector3::new(q[2], q[1], q[0])).amax() < 1e-13);
    }
}

/// A grid over every sequence: middle angles across the principal range
/// including both singular ends, outer angles across a full turn.
#[test]
fn round_trips_over_a_grid_including_gimbal_lock() {
    for s in EulerSequence::ALL {
        let middles: Vec<f64> = if s.is_proper() {
            (0..=12).map(|i| PI * f64::from(i) / 12.0).collect()
        } else {
            (-6..=6).map(|i| FRAC_PI_2 * f64::from(i) / 6.0).collect()
        };
        for &b in &middles {
            for i in -4..=4 {
                for k in -4..=4 {
                    let (a, c) = (0.77 * f64::from(i), 0.73 * f64::from(k));
                    let angles = Vector3::new(a, b, c);
                    let r = dcm_from_euler(s, &angles);
                    assert!(is_valid_rotation_matrix(&r, 1e-14));
                    let got = euler_from_dcm(s, &r);
                    assert!(got.iter().all(|x| x.is_finite()), "{s:?} {angles:?}");
                    // The same rotation, whatever the decomposition.
                    close_m(&dcm_from_euler(s, &got), &r, 4e-15);
                    let q = quaternion_from_euler(s, &angles);
                    close_m(&q.to_rotation_matrix(), &r, 4e-15);
                    close_m(&dcm_from_euler(s, &euler_from_quaternion(s, &q)), &r, 4e-15);
                }
            }
        }
    }
}

#[test]
fn gimbal_lock_puts_the_whole_rotation_in_the_first_angle() {
    // Tait-Bryan at ±π/2 and proper Euler at 0 and π: the third angle is
    // 0 and the first carries a + c (or a - c), exactly.
    for s in EulerSequence::ALL {
        let singular = if s.is_proper() {
            [0.0, PI]
        } else {
            [FRAC_PI_2, -FRAC_PI_2]
        };
        for b in singular {
            let r = dcm_from_euler(s, &Vector3::new(0.4, b, 0.25));
            let got = euler_from_dcm(s, &r);
            assert_eq!(got[2], 0.0, "{s:?} at {b}");
            close(got[1], b, 1e-15);
            close_m(&dcm_from_euler(s, &got), &r, 1e-15);
        }
    }
}

#[test]
fn matrices_rounded_past_one_give_no_nan() {
    // The C++ took asin/acos of one element unclamped: a matrix whose
    // element rounds to 1 + ε gave NaN.
    for s in EulerSequence::ALL {
        let b = if s.is_proper() { 0.0 } else { FRAC_PI_2 };
        let mut r = dcm_from_euler(s, &Vector3::new(0.3, b, 0.0));
        r.iter_mut().for_each(|x| *x *= 1.0 + f64::EPSILON);
        let got = euler_from_dcm(s, &r);
        assert!(got.iter().all(|x| x.is_finite()), "{s:?}: {got:?}");
    }
}

#[test]
fn ported_cpp_cases() {
    // test_euler_sequences.cpp: a 90° yaw in ZYX turns x into y; ZXZ with
    // only precession is a z rotation.
    let r = dcm_from_euler(EulerSequence::ZYX, &Vector3::new(FRAC_PI_2, 0.0, 0.0));
    assert!((r * Vector3::x() - Vector3::y()).amax() < 1e-15);
    let r = dcm_from_euler(EulerSequence::ZXZ, &Vector3::new(0.5, 0.0, 0.0));
    close(r[(0, 0)], Float::cos(0.5), 1e-16);
    close(r[(1, 0)], Float::sin(0.5), 1e-16);
    // The C++ ZXZ lock formula was wrong at e₂ = π; it is exact here.
    let r = dcm_from_euler(EulerSequence::ZXZ, &Vector3::new(0.5, PI, 0.0));
    let got = euler_from_dcm(EulerSequence::ZXZ, &r);
    close(got[0], 0.5, 1e-15);
}
