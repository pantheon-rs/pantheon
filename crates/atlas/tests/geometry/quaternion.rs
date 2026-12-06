//! Quaternions: ports of Metis `tests/math/test_quaternion.cpp`, plus round
//! trips between every representation, gimbal lock, the small-angle series,
//! slerp and range extremes.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use atlas::linalg::{Matrix3, Vector3, Vector4};
use atlas::quaternion::{Quaternion, slerp};
use atlas::rotation::{is_valid_rotation_matrix, rotation_matrix_from_euler_angles};

use super::{MaxError, attitudes, close, close_m, same_rotation};

// --- Quaternion algebra (test_quaternion.cpp) ---

#[test]
fn construction_matches_metis() {
    let id = Quaternion::<f64>::default();
    assert_eq!(id, Quaternion::identity());
    assert_eq!((id.w, id.x), (1.0, 0.0));
    let a = Quaternion::new(1.0, 2.0, 3.0, 4.0);
    assert_eq!((a.w, a.z), (1.0, 4.0));
    assert_eq!(
        Quaternion::from_coeffs(&Vector4::new(1.0, 2.0, 3.0, 4.0)),
        a
    );
    assert_eq!(a.coeffs(), Vector4::new(1.0, 2.0, 3.0, 4.0));
    assert_eq!(a.vector(), Vector3::new(2.0, 3.0, 4.0));
    assert_eq!(a.squared_norm(), 30.0);
    assert_eq!(a.norm(), 30.0_f64.sqrt());
    close(a.normalized().norm(), 1.0, 1e-15);
}

#[test]
fn algebra_matches_metis() {
    let i = Quaternion::new(0.0, 1.0, 0.0, 0.0);
    let j = Quaternion::new(0.0, 0.0, 1.0, 0.0);
    let k = Quaternion::new(0.0, 0.0, 0.0, 1.0);
    assert_eq!(i * j, k);
    assert_eq!(j * i, -k);
    assert_eq!(j * k, i);
    assert_eq!(i * i, -Quaternion::identity());
    assert_eq!(j.conjugate().y, -1.0);
    assert_eq!(j.inverse().y, -1.0);
    let a = Quaternion::new(1.0, 1.0, 1.0, 1.0);
    let inv = a.inverse();
    assert_eq!((inv.w, inv.x), (0.25, -0.25));
    assert_eq!(a * inv, Quaternion::identity());
    assert_eq!(a + i, Quaternion::new(1.0, 2.0, 1.0, 1.0));
    assert_eq!(a.scale(2.0), Quaternion::new(2.0, 2.0, 2.0, 2.0));
    // A non-unit inverse.
    let b = Quaternion::new(0.5, -1.5, 2.0, 0.25);
    let one = b * b.inverse();
    close(
        (one.coeffs() - Vector4::new(1.0, 0.0, 0.0, 0.0)).err(),
        0.0,
        1e-15,
    );
}

#[test]
fn rotation_matches_metis() {
    let yaw = FRAC_PI_2;
    let q = Quaternion::from_euler(0.0, 0.0, yaw);
    let v = q.rotate(&Vector3::x());
    assert!((v - Vector3::y()).err() < 1e-15);
    same_rotation(&Quaternion::from_axis_angle(&Vector3::z(), yaw), &q, 1e-15);
    same_rotation(
        &Quaternion::from_rotation_vector(&(Vector3::z() * yaw)),
        &q,
        1e-15,
    );
    // The axis need not be unit length.
    same_rotation(
        &Quaternion::from_axis_angle(&(Vector3::z() * 3.0), yaw),
        &q,
        1e-15,
    );
}

#[test]
fn rotate_agrees_with_matrix_and_composes() {
    let v = Vector3::new(0.3, -1.2, 2.5);
    let all = attitudes(30);
    for pair in all.windows(2) {
        let [r, p, y] = pair[0];
        let a = Quaternion::from_euler(r, p, y);
        let [r2, p2, y2] = pair[1];
        let b = Quaternion::from_euler(r2, p2, y2);
        let m = rotation_matrix_from_euler_angles(r, p, y);
        close_m(&a.to_rotation_matrix(), &m, 1e-15);
        assert!((a.rotate(&v) - m * v).err() < 1e-14);
        assert!(((a * b).rotate(&v) - a.rotate(&b.rotate(&v))).err() < 1e-14);
        assert!((a.conjugate().rotate(&a.rotate(&v)) - v).err() < 1e-14);
        // Length is preserved.
        close(a.rotate(&v).norm(), v.norm(), 1e-14);
    }
}

// --- Conversions ---

#[test]
fn conversions_round_trip_away_from_gimbal_lock() {
    // Metis: (0.5, -0.3, 1.2) through the matrix and back.
    let q = Quaternion::from_euler(0.5, -0.3, 1.2);
    let back = Quaternion::from_rotation_matrix(&q.to_rotation_matrix());
    close(q.coeffs().dot(&back.coeffs()).abs(), 1.0, 1e-15);
    let e = q.to_euler();
    close(e[0], 0.5, 1e-15);
    close(e[1], -0.3, 1e-15);
    close(e[2], 1.2, 1e-15);
    for [r, p, y] in attitudes(200) {
        let q = Quaternion::from_euler(r, p, y);
        let m = q.to_rotation_matrix();
        same_rotation(&Quaternion::from_rotation_matrix(&m), &q, 1e-15);
        let e = q.to_euler();
        close(e[0], r, 1e-12);
        close(e[1], p, 1e-12);
        close(e[2], y, 1e-12);
        let v = q.to_rotation_vector();
        same_rotation(&Quaternion::from_rotation_vector(&v), &q, 1e-15);
        assert!(v.norm() <= PI);
    }
}

#[test]
fn rotation_matrix_branches_match_metis() {
    // 180° about each axis: trace -1, each diagonal element largest once.
    let cases = [
        (
            Vector3::new(1.0, -1.0, -1.0),
            Vector4::new(0.0, 1.0, 0.0, 0.0),
        ),
        (
            Vector3::new(-1.0, 1.0, -1.0),
            Vector4::new(0.0, 0.0, 1.0, 0.0),
        ),
        (
            Vector3::new(-1.0, -1.0, 1.0),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
        ),
    ];
    for (diagonal, want) in cases {
        let q = Quaternion::from_rotation_matrix(&Matrix3::from_diagonal(&diagonal));
        same_rotation(&q, &Quaternion::from_coeffs(&want), 0.0);
    }
    // Near-180° rotations about skew axes reach the diagonal branches with
    // every off-diagonal element in play.
    for axis in [
        Vector3::new(1.0, 0.2, -0.1),
        Vector3::new(0.3, -1.0, 0.2),
        Vector3::new(-0.2, 0.1, 1.0),
        Vector3::new(1.0, 1.0, 1.0),
    ] {
        for angle in [PI, PI - 1e-3, 2.5] {
            let q = Quaternion::from_axis_angle(&axis, angle);
            same_rotation(
                &Quaternion::from_rotation_matrix(&q.to_rotation_matrix()),
                &q,
                1e-15,
            );
        }
    }
}

#[test]
fn gimbal_lock_keeps_the_rotation() {
    for pitch in [FRAC_PI_2, -FRAC_PI_2] {
        for (roll, yaw) in [(0.0, 0.7), (0.3, 0.7), (-2.0, 2.9), (1.0, -3.0)] {
            let q = Quaternion::from_euler(roll, pitch, yaw);
            let e = q.to_euler();
            close(e[1], pitch, 1e-15);
            assert_eq!(e[0], 0.0, "roll is zeroed at lock");
            let m = rotation_matrix_from_euler_angles(e[0], e[1], e[2]);
            close_m(&m, &q.to_rotation_matrix(), 1e-15);
        }
    }
    // Metis: pitch ±π/2 alone.
    close(
        Quaternion::from_euler(0.0, FRAC_PI_2, 0.0).to_euler()[1],
        FRAC_PI_2,
        1e-15,
    );
    close(
        Quaternion::from_euler(0.0, -FRAC_PI_2, 0.0).to_euler()[1],
        -FRAC_PI_2,
        1e-15,
    );
    // Next to lock the general formula still rebuilds the rotation to the
    // accuracy Euler angles allow there.
    for gap in [1e-3, 1e-6] {
        let q = Quaternion::from_euler(0.4, FRAC_PI_2 - gap, -1.1);
        let e = q.to_euler();
        let m = rotation_matrix_from_euler_angles(e[0], e[1], e[2]);
        close_m(&m, &q.to_rotation_matrix(), 1e-15 / gap);
    }
}

#[test]
fn rotation_vectors_are_exact_near_zero() {
    let zero = Vector3::<f64>::zeros();
    assert_eq!(
        Quaternion::from_rotation_vector(&zero),
        Quaternion::identity()
    );
    assert_eq!(Quaternion::identity().to_rotation_vector(), zero);
    for scale in [1e-9, 1e-7, 1e-5, 1e-3, 0.5, 3.0] {
        let v = Vector3::new(0.6, -0.8, 0.0) * scale;
        let q = Quaternion::from_rotation_vector(&v);
        let angle = v.norm();
        let want = Quaternion::new(
            (angle / 2.0).cos(),
            0.6 * (angle / 2.0).sin(),
            -0.8 * (angle / 2.0).sin(),
            0.0,
        );
        same_rotation(&q, &want, 4e-16);
        assert!((q.to_rotation_vector() - v).err() <= 1e-16 * scale.max(1.0) * 4.0);
        // Either sign gives the same rotation vector.
        assert!(((-q).to_rotation_vector() - v).err() <= 1e-16 * scale.max(1.0) * 4.0);
    }
    // Scale does not matter for the inverse map.
    let p = Quaternion::from_rotation_vector(&Vector3::new(0.1, 0.2, -0.3));
    assert!((p.scale(3.0).to_rotation_vector() - Vector3::new(0.1, 0.2, -0.3)).err() < 1e-15);
}

// --- Slerp ---

#[test]
fn slerp_matches_metis() {
    let q0 = Quaternion::from_euler(0.0, 0.0, 0.0);
    let q1 = Quaternion::from_euler(0.0, 0.0, FRAC_PI_2);
    close(slerp(&q0, &q1, 0.5).to_euler()[2], FRAC_PI_4, 1e-15);
    // Shortest path from either sign.
    close(slerp(&q0, &-q1, 0.5).to_euler()[2], FRAC_PI_4, 1e-15);
    // Near identity.
    let tiny = Quaternion::from_euler(0.0, 0.0, 1e-8);
    close(slerp(&q0, &tiny, 0.5).to_euler()[2], 0.5e-8, 1e-22);
    // Endpoints of a 180° turn.
    let half_turn = Quaternion::new(0.0, 1.0, 0.0, 0.0);
    assert_eq!(slerp(&q0, &half_turn, 0.0).w, 1.0);
    close(slerp(&q0, &half_turn, 1.0).x, 1.0, 1e-15);
}

#[test]
fn slerp_turns_at_constant_rate() {
    let a = Quaternion::from_euler(0.2, -0.4, 1.0);
    let b = Quaternion::from_euler(-1.3, 0.6, -2.0);
    let total = (a.conjugate() * b).to_rotation_vector().norm();
    for t in [0.0, 0.1, 0.25, 0.5, 0.9, 1.0] {
        let s = slerp(&a, &b, t);
        close(s.norm(), 1.0, 1e-15);
        close(
            (a.conjugate() * s).to_rotation_vector().norm(),
            t * total,
            1e-14,
        );
    }
    same_rotation(&slerp(&a, &b, 1.0), &b, 1e-15);
    // Across the series threshold the result is continuous.
    for angle in [1e-3, 2.1e-4, 1.9e-4, 1e-6, 0.0] {
        let c = a * Quaternion::from_rotation_vector(&(Vector3::new(0.0, 0.6, 0.8) * angle));
        let s = slerp(&a, &c, 0.3);
        let want =
            a * Quaternion::from_rotation_vector(&(Vector3::new(0.0, 0.6, 0.8) * angle * 0.3));
        same_rotation(&s, &want, 4e-16);
    }
}

#[test]
fn scale_independence_and_edge_cases() {
    // Norm, normalization and inverse do not overflow or underflow.
    let big = Quaternion::new(1e200, 0.0, 0.0, 0.0);
    assert_eq!(big.norm(), 1e200);
    assert_eq!(big.normalized(), Quaternion::identity());
    assert_eq!(big.inverse().w, 1e-200);
    let small = Quaternion::new(0.0, 3e-200, 0.0, 4e-200);
    close(small.norm(), 5e-200, 1e-214);
    assert_eq!(Quaternion::new(0.0, 0.0, 0.0, 0.0).norm(), 0.0);
    // The rotation vector depends only on |u| / w, at any scale.
    let want = Vector3::new(FRAC_PI_2, 0.0, 0.0);
    for s in [1.0, 1e-7, 1e-200, 1e200, -3.0, f64::from_bits(1), 1e-310] {
        let v = Quaternion::new(s, s, 0.0, 0.0).to_rotation_vector();
        assert!((v - want).err() < 1e-15, "scale {s}: {v}");
    }
    let tiny_angle = Quaternion::new(1e-150, 1e-160, 0.0, 0.0).to_rotation_vector();
    close(tiny_angle[0], 2e-10, 1e-25);
    // A reflection fails whatever the tolerance.
    let reflection = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
    assert!(!is_valid_rotation_matrix(&reflection, 3.0));
}

#[test]
fn helpers_reject_nan() {
    let nan_quaternion = Quaternion::new(f64::NAN, 0.0, 0.0, 1.0);
    let identity = Quaternion::new(0.0, 0.0, 0.0, 1.0);
    let mut nan_matrix = Matrix3::identity();
    nan_matrix[(0, 1)] = f64::NAN;
    let quaternion = std::panic::catch_unwind(|| same_rotation(&nan_quaternion, &identity, 1.0));
    let matrix = std::panic::catch_unwind(|| close_m(&nan_matrix, &Matrix3::identity(), 1.0));
    assert!(
        quaternion.is_err(),
        "same_rotation accepted a NaN coefficient"
    );
    assert!(matrix.is_err(), "close_m accepted a NaN entry");
}
