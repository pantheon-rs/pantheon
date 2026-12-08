//! Vehicle frames: angle conventions, the C++ Vulcan's cases, and traces.

#![allow(clippy::float_cmp)] // Exact cases compare exactly.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI};

use atlas::linalg::{Matrix3, Vector3};
use atlas::quaternion::Quaternion;
use mercury::testing::{Options, assert_differentiable};
use mercury::{Function, model};
use vulcan::air_data::alpha_beta_rad;
use vulcan::vehicle_frames::{
    dcm_body_from_ned, dcm_path_from_ned, dcm_stability_from_body, dcm_wind_from_body,
    flight_path_angles_rad,
};

fn assert_rotation(c: &Matrix3<f64>) {
    assert!((c * c.transpose() - Matrix3::identity()).amax() < 1e-15);
    assert!((c.determinant() - 1.0).abs() < 1e-15);
}

#[test]
fn body_axes_follow_yaw_pitch_roll() {
    assert_eq!(dcm_body_from_ned(0.0, 0.0, 0.0), Matrix3::identity());
    // Yawed 90°: east is the nose.
    let c = dcm_body_from_ned(0.0, 0.0, FRAC_PI_2);
    assert!((c * Vector3::new(0.0, 1.0, 0.0) - Vector3::x()).amax() < 1e-16);
    // Pitched up 90°: up is the nose.
    let c = dcm_body_from_ned(0.0, FRAC_PI_2, 0.0);
    assert!((c * Vector3::new(0.0, 0.0, -1.0) - Vector3::x()).amax() < 1e-16);
    // Rolled right 90°: down is the right wing.
    let c = dcm_body_from_ned(FRAC_PI_2, 0.0, 0.0);
    assert!((c * Vector3::z() - Vector3::y()).amax() < 1e-16);
    // It is the transpose of the quaternion's body-to-NED rotation.
    let (roll, pitch, yaw) = (0.3, -0.4, 2.2);
    let q = Quaternion::from_euler(roll, pitch, yaw);
    let c = dcm_body_from_ned(roll, pitch, yaw);
    assert!((c - q.to_rotation_matrix().transpose()).amax() < 1e-15);
    assert_rotation(&c);
}

#[test]
fn flight_path_angles_port_the_cpp_cases() {
    let (gamma, chi) = flight_path_angles_rad(&Vector3::new(100.0, 0.0, 0.0));
    assert_eq!((gamma, chi), (0.0, 0.0));
    // Climbing east at 45°.
    let (gamma, chi) = flight_path_angles_rad(&Vector3::new(
        0.0,
        100.0 * FRAC_PI_4.cos(),
        -100.0 * FRAC_PI_4.sin(),
    ));
    assert!((gamma - FRAC_PI_4).abs() < 1e-15 && (chi - FRAC_PI_2).abs() < 1e-15);
    // Descending south at 30°.
    let (gamma, chi) = flight_path_angles_rad(&Vector3::new(
        -100.0 * FRAC_PI_6.cos(),
        0.0,
        100.0 * FRAC_PI_6.sin(),
    ));
    assert!((gamma + FRAC_PI_6).abs() < 1e-15 && (chi - PI).abs() < 1e-15);
    // At rest and straight up: zero course, finite angles.
    assert_eq!(flight_path_angles_rad(&Vector3::<f64>::zeros()), (0.0, 0.0));
    let (gamma, chi) = flight_path_angles_rad(&Vector3::new(0.0, 0.0, -50.0));
    assert_eq!((gamma, chi), (FRAC_PI_2, 0.0));
}

#[test]
fn path_axes_put_the_velocity_on_x_with_y_to_the_right() {
    for v in [
        Vector3::new(100.0, 0.0, 0.0),
        Vector3::new(0.0, 100.0, 0.0),
        Vector3::new(-30.0, 40.0, -12.0),
        Vector3::new(0.0, 0.0, 25.0),
    ] {
        let c = dcm_path_from_ned(&v);
        assert_rotation(&c);
        assert!((c * v - Vector3::new(v.norm(), 0.0, 0.0)).amax() < 1e-12);
        // y is horizontal.
        assert!(c[(1, 2)].abs() < 1e-16);
    }
    // Flying north, right is east and z is down. The C++ Vulcan's y here
    // was west, which made z up.
    let c = dcm_path_from_ned(&Vector3::new(100.0, 0.0, 0.0));
    assert!((c - Matrix3::identity()).amax() < 1e-16);
    assert_eq!(
        dcm_path_from_ned(&Vector3::<f64>::zeros()),
        Matrix3::identity()
    );
}

#[test]
fn wind_axes_align_the_air_velocity() {
    for (alpha, beta) in [(0.1_f64, 0.05_f64), (-0.3, 0.4), (1.2, -0.7)] {
        let v_body = Vector3::new(
            alpha.cos() * beta.cos(),
            beta.sin(),
            alpha.sin() * beta.cos(),
        ) * 80.0;
        let (a, b) = alpha_beta_rad(&v_body);
        assert!((a - alpha).abs() < 1e-15 && (b - beta).abs() < 1e-15);
        let wind = dcm_wind_from_body(alpha, beta);
        assert_rotation(&wind);
        assert!((wind * v_body - Vector3::new(80.0, 0.0, 0.0)).amax() < 1e-13);
        let stability = dcm_stability_from_body(alpha);
        assert_rotation(&stability);
        // In stability axes the air velocity has no z component.
        assert!((stability * v_body).z.abs() < 1e-13);
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let v = Vector3::new(x[0], x[1], x[2]);
        let (gamma, chi) = flight_path_angles_rad(&v);
        let mut out = vec![gamma, chi];
        out.extend(dcm_path_from_ned(&v).iter().copied());
        out.extend(dcm_body_from_ned(x[3], x[4], x[5]).iter().copied());
        out.extend(dcm_wind_from_body(x[3], x[4]).iter().copied());
        out.extend(dcm_stability_from_body(x[5]).iter().copied());
        out
    });
    let points: [&[f64]; 2] = [
        &[120.0, -35.0, -8.0, 0.2, -0.3, 1.9],
        &[-5.0, 60.0, 30.0, -1.0, 0.6, -2.5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn flight_path_angles_have_finite_derivatives_at_rest_and_vertical() {
    let f = Function::trace("angles", &[("v", 3)], &["gamma_chi"], |x| {
        let (gamma, chi) = flight_path_angles_rad(&Vector3::new(x[0][0], x[0][1], x[0][2]));
        vec![vec![gamma, chi]]
    })
    .unwrap();
    let jacobian = f.jacobian(0, 0).unwrap();
    for v in [[0.0; 3], [0.0, 0.0, -40.0]] {
        let j = jacobian.eval(&[&v]).unwrap()[0].clone();
        assert!(
            j.as_slice().iter().all(|d| d.is_finite()),
            "{v:?}: {:?}",
            j.as_slice()
        );
    }
}
