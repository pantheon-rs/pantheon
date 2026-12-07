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

// --- DCM utilities, axis-angle and kinematics (C++ Vulcan tests/rotations/) ---

use atlas::Float;
use atlas::linalg::normalize;
use atlas::quaternion::Quaternion;
use atlas::rotation::{
    axis_angle_from_dcm, body_rate_from_dcm_rate, dcm_from_axis_angle, dcm_from_rotation_vector,
    dcm_from_small_angle, dcm_rate, rotation_vector_from_dcm, skew, small_angle_from_dcm, unskew,
};

#[test]
fn skew_is_the_cross_product() {
    let (v, w) = (Vector3::new(1.0, -2.0, 3.0), Vector3::new(0.5, 4.0, -1.5));
    assert_eq!(skew(&v) * w, v.cross(&w));
    assert_eq!(skew(&v).transpose(), -skew(&v));
    assert_eq!(unskew(&skew(&v)), v);
}

#[test]
fn small_angles() {
    let theta = Vector3::new(1e-3, -2e-3, 0.5e-3);
    assert!((small_angle_from_dcm(&dcm_from_small_angle(&theta)) - theta).err() < 1e-18);
    // Against the exact rotation, the first-order matrix is off by O(θ²).
    let exact = dcm_from_rotation_vector(&theta);
    assert!((dcm_from_small_angle(&theta) - exact).err() < 3e-6);
    // For a true rotation, the antisymmetric part is sin θ times the axis.
    let v = Vector3::new(0.3, 0.2, -0.1);
    let n = v.norm();
    assert!(
        (small_angle_from_dcm(&dcm_from_rotation_vector(&v)) - v * (Float::sin(n) / n)).err()
            < 1e-16
    );
}

#[test]
fn rodrigues_matches_the_quaternion() {
    for [a, b, c] in attitudes(40) {
        let v = Vector3::new(a, b, c);
        let q = Quaternion::from_rotation_vector(&v);
        close_m(
            &dcm_from_rotation_vector(&v),
            &q.to_rotation_matrix(),
            2e-15,
        );
        close_m(
            &dcm_from_axis_angle(&(v * 3.0), v.norm()),
            &q.to_rotation_matrix(),
            2e-15,
        );
    }
    // Zero and tiny vectors, through the series.
    assert_eq!(
        dcm_from_rotation_vector(&Vector3::<f64>::zeros()),
        Matrix3::identity()
    );
    let tiny = Vector3::new(1e-9, 0.0, 0.0);
    close_m(
        &dcm_from_rotation_vector(&tiny),
        &rotation_matrix_3d(Axis::X, 1e-9),
        1e-18,
    );
}

#[test]
fn rotation_vectors_at_zero_small_and_pi() {
    assert_eq!(
        rotation_vector_from_dcm(&Matrix3::<f64>::identity()),
        Vector3::zeros()
    );
    let (axis, angle) = axis_angle_from_dcm(&Matrix3::<f64>::identity());
    assert_eq!((axis, angle), (Vector3::z(), 0.0));
    for v in [
        Vector3::new(1e-7, -2e-7, 3e-8),
        Vector3::new(0.4, -1.1, 0.9),
        Vector3::new(0.0, 0.0, 3.0),
    ] {
        assert!((rotation_vector_from_dcm(&dcm_from_rotation_vector(&v)) - v).err() < 1e-15);
        let (axis, angle) = axis_angle_from_dcm(&dcm_from_rotation_vector(&v));
        close(angle, v.norm(), 1e-15);
        assert!((axis - normalize(&v)).err() < 1e-8);
    }
    // At π the C++ divided by sin θ ≈ 0; here the axis is exact, up to sign.
    let axis = normalize(&Vector3::new(1.0, 2.0, -2.0));
    let v = rotation_vector_from_dcm(&dcm_from_axis_angle(&axis, PI));
    close(v.norm(), PI, 1e-15);
    assert!((v / PI - axis).err().min((v / PI + axis).err()) < 1e-15);
}

#[test]
fn dcm_kinematics() {
    let r = rotation_matrix_from_euler_angles(0.3, -0.2, 1.4);
    let omega = Vector3::new(0.1, -0.4, 0.25);
    let r_dot = dcm_rate(&r, &omega);
    assert!((body_rate_from_dcm_rate(&r, &r_dot) - omega).err() < 1e-16);
    // Against a central difference of R(t) = R exp([ω]× t).
    let h = 1e-6;
    let fd = (r * dcm_from_rotation_vector(&(omega * h))
        - r * dcm_from_rotation_vector(&(omega * -h)))
        / (2.0 * h);
    assert!((fd - r_dot).err() < 1e-9);
}
