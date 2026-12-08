//! Rail launch against the rail frame, statics and friction.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::local_frames::dcm_rail_from_ned;
use vulcan::rail_launch::{
    on_rail, rail_acceleration_mps2, rail_direction_ned, rail_position_m, rail_q_ned_from_body,
    rail_reaction_force_body_n, rail_velocity_mps,
};

#[test]
fn direction_and_attitude_agree_with_the_rail_frame() {
    for (az, el) in [(0.0_f64, 0.0_f64), (1.2, 0.3), (-2.0, 1.4), (3.0, 1.55)] {
        let d = rail_direction_ned(az, el);
        let row = dcm_rail_from_ned(az, el).row(0).transpose();
        assert!((d - row).norm() < 1e-15);
        let along = rail_q_ned_from_body(az, el).rotate(&Vector3::x());
        assert!((along - d).norm() < 1e-15, "{az}, {el}");
    }
}

/// A vehicle resting on an inclined rail: weight along the rail pulls it
/// back, and the rail carries the weight across it.
#[test]
fn statics_and_friction() {
    let (m, g, el) = (20.0, 9.81, 80_f64.to_radians());
    let none = Vector3::zeros();
    let reaction = rail_reaction_force_body_n(&none, m, g, el);
    assert!((reaction - Vector3::new(0.0, 0.0, -m * g * el.cos())).norm() < 1e-12);
    assert!((rail_acceleration_mps2(0.0, &none, m, g, el, 0.5) + g * el.sin()).abs() < 1e-12);
    // Moving up, friction from the weight's normal share opposes it; the
    // C++ Vulcan left it out.
    let thrust = Vector3::new(600.0, 0.0, 0.0);
    let up = rail_acceleration_mps2(5.0, &thrust, m, g, el, 0.2);
    assert!((up - ((600.0 - 0.2 * m * g * el.cos()) / m - g * el.sin())).abs() < 1e-12);
    let down = rail_acceleration_mps2(-5.0, &thrust, m, g, el, 0.2);
    assert!(down > up);
    // A side load adds to the normal load in quadrature.
    let side = Vector3::new(600.0, 30.0, 0.0);
    let n = 30.0_f64.hypot(m * g * el.cos());
    let a = rail_acceleration_mps2(5.0, &side, m, g, el, 0.2);
    assert!((a - ((600.0 - 0.2 * n) / m - g * el.sin())).abs() < 1e-12);
}

#[test]
fn on_rail_and_kinematics() {
    assert_eq!(on_rail(-0.1, 3.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(on_rail(0.0, 3.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(on_rail(2.999, 3.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(on_rail(3.0, 3.0).to_bits(), 0.0_f64.to_bits());
    let d = rail_direction_ned(0.5, 1.2);
    let origin = Vector3::new(10.0, -4.0, 0.0);
    assert!((rail_position_m(2.0, &origin, &d) - (origin + d * 2.0)).norm() < 1e-15);
    assert!((rail_velocity_mps(7.0, &d).norm() - 7.0).abs() < 1e-14);
}

#[test]
fn rail_traces() {
    let m = model!(|x| {
        let f = Vector3::new(x[0] * 100.0, x[1], x[2]);
        let mut out = vec![
            rail_acceleration_mps2(x[3], &f, x[4] * 10.0, 9.81.into(), x[5], 0.2.into()),
            on_rail(x[3], 3.0.into()),
        ];
        out.extend(rail_direction_ned(x[1], x[5]).iter().copied());
        out.extend(
            rail_reaction_force_body_n(&f, x[4], 9.81.into(), x[5])
                .iter()
                .copied(),
        );
        let q = rail_q_ned_from_body(x[1], x[5]);
        out.extend([q.w, q.x, q.y, q.z]);
        out
    });
    let points: [&[f64]; 2] = [
        &[5.0, 0.3, -2.0, 1.0, 2.0, 1.2],
        &[6.0, -1.0, 3.0, -0.5, 1.5, 0.4],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
