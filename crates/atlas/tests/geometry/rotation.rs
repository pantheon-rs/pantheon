//! Rotation matrices and Euler angles: ports of Metis
//! `tests/math/test_rotations.cpp`.

use std::f64::consts::{FRAC_PI_2, PI};

use atlas::linalg::{Matrix2, Matrix3, Vector3};
use atlas::rotation::{
    Axis, is_valid_rotation_matrix, rotation_matrix_2d, rotation_matrix_3d,
    rotation_matrix_from_euler_angles,
};

use super::{MaxError, attitudes, close, close_m};

#[test]
fn principal_rotations_match_metis() {
    let r2 = rotation_matrix_2d(FRAC_PI_2);
    close(r2[(0, 0)], 0.0, 1e-15);
    assert_eq!(r2[(0, 1)], -1.0);
    let r3 = rotation_matrix_3d(Axis::Z, FRAC_PI_2);
    close(r3[(0, 0)], 0.0, 1e-15);
    assert_eq!(r3[(0, 1)], -1.0);
    assert_eq!(r3[(2, 2)], 1.0);
    let theta = 0.1;
    assert_eq!(rotation_matrix_3d(Axis::X, theta)[(1, 1)], theta.cos());
    assert_eq!(rotation_matrix_3d(Axis::Y, theta)[(0, 0)], theta.cos());
    assert_eq!(rotation_matrix_3d(Axis::Z, theta)[(0, 0)], theta.cos());
    // Right-handed: each axis turns the next into the one after.
    let turn = |axis, from: Vector3<f64>, to: Vector3<f64>| {
        assert!((rotation_matrix_3d(axis, FRAC_PI_2) * from - to).err() < 1e-15);
    };
    turn(Axis::X, Vector3::y(), Vector3::z());
    turn(Axis::Y, Vector3::z(), Vector3::x());
    turn(Axis::Z, Vector3::x(), Vector3::y());
    // The 2-D rotation is the top-left block of the z rotation.
    let a = 0.7;
    let z = rotation_matrix_3d(Axis::Z, a);
    assert_eq!(
        rotation_matrix_2d(a),
        Matrix2::new(z[(0, 0)], z[(0, 1)], z[(1, 0)], z[(1, 1)])
    );
}

#[test]
fn euler_matrix_is_yaw_pitch_roll_product() {
    let r = rotation_matrix_from_euler_angles(PI, 0.0, 0.0);
    close_m(
        &r,
        &Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0)),
        1e-15,
    );
    for [roll, pitch, yaw] in attitudes(20) {
        let product = rotation_matrix_3d(Axis::Z, yaw)
            * rotation_matrix_3d(Axis::Y, pitch)
            * rotation_matrix_3d(Axis::X, roll);
        close_m(
            &rotation_matrix_from_euler_angles(roll, pitch, yaw),
            &product,
            1e-15,
        );
    }
}

#[test]
fn rotation_matrices_are_recognized() {
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_2d(FRAC_PI_2),
        1e-9
    ));
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_3d(Axis::Z, FRAC_PI_2),
        1e-9
    ));
    assert!(is_valid_rotation_matrix(
        &rotation_matrix_from_euler_angles(PI, 0.0, 0.0),
        1e-9
    ));
    for [r, p, y] in attitudes(10) {
        assert!(is_valid_rotation_matrix(
            &rotation_matrix_from_euler_angles(r, p, y),
            1e-12
        ));
    }
    assert!(!is_valid_rotation_matrix(
        &(Matrix3::identity() * 2.0),
        1e-9
    ));
    // Orthogonal, but a reflection.
    let reflection = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
    assert!(!is_valid_rotation_matrix(&reflection, 1e-9));
    let swap = Matrix2::new(0.0, 1.0, 1.0, 0.0);
    assert!(!is_valid_rotation_matrix(&swap, 1e-9));
    assert!(!is_valid_rotation_matrix(&Matrix3::zeros(), 1e-9));
    let mut nan = Matrix3::identity();
    nan[(1, 2)] = f64::NAN;
    assert!(!is_valid_rotation_matrix(&nan, 1e-9));
    // The tolerance applies: a slightly scaled rotation passes a loose one.
    let scaled = rotation_matrix_3d(Axis::X, 0.3) * (1.0 + 1e-6);
    assert!(is_valid_rotation_matrix(&scaled, 1e-5));
    assert!(!is_valid_rotation_matrix(&scaled, 1e-7));
}
