//! An aircraft's coordinated turn: Euler angles, rotation matrices and
//! quaternions, finite-difference rates, discrete integration, and the
//! sensitivity of the final heading to the bank angle from the same model
//! traced.

#![allow(clippy::many_single_char_names)] // r, p, y and q mirror the math.

use std::f64::consts::PI;

use mercury::linalg::Vector3;
use mercury::quaternion::{Quaternion, slerp};
use mercury::rotation::{is_valid_rotation_matrix, rotation_matrix_from_euler_angles};
use mercury::surrogate::{SigmoidType, sigmoid};
use mercury::{
    CurvatureMethod, DiscreteMethod, Endpoints, Function, Grid, Order, Scalar, gradient,
    integrate_discrete_intervals, integrate_discrete_squared_curvature, linspace,
};

/// Turn rate at full bank, rad/s.
const TURN_RATE: f64 = 0.15;

/// Roll, pitch and yaw over `times`: roll into `bank` over the first
/// second, hold it, roll out over the last; pitch up slightly with bank;
/// integrate yaw at a rate proportional to `sin(roll)`.
fn maneuver<T: Scalar>(bank: T, times: &[f64]) -> [Vec<T>; 3] {
    let end = times[times.len() - 1];
    let step = |x: f64| T::from(sigmoid(x * 5.0, SigmoidType::Tanh, 0.0, 1.0));
    let roll: Vec<T> = times
        .iter()
        .map(|&t| {
            if t < 1.0 {
                bank * step(t - 0.5)
            } else if t < end - 1.0 {
                bank
            } else {
                bank * (T::one() - step(t - (end - 0.5)))
            }
        })
        .collect();
    let pitch = roll.iter().map(|&r| r / bank * 0.02).collect();
    let mut yaw = vec![T::zero()];
    for (i, w) in times.windows(2).enumerate() {
        let rate = (roll[i].sin() / bank.sin()) * TURN_RATE;
        yaw.push(yaw[i] + rate * (w[1] - w[0]));
    }
    [roll, pitch, yaw]
}

fn main() -> mercury::Result<()> {
    let degrees = 180.0 / PI;
    let n = 51;
    let t = linspace(0.0, 5.0, n)?;
    let grid = Grid::Points(&t);
    let bank = 30.0 / degrees;

    println!("1. Coordinated turn: {n} samples over {} s", t[n - 1]);
    let [roll, pitch, yaw] = maneuver(bank, &t);
    println!(
        "   bank {:.1} deg, heading change {:.3} deg",
        bank * degrees,
        yaw[n - 1] * degrees
    );

    println!("2. Attitude at t = {} s", t[n / 2]);
    let (r, p, y) = (roll[n / 2], pitch[n / 2], yaw[n / 2]);
    let body_to_earth = rotation_matrix_from_euler_angles(r, p, y);
    assert!(is_valid_rotation_matrix(&body_to_earth, 1e-12));
    let forward = body_to_earth * Vector3::x();
    println!("   forward (earth) {:.6?}", forward.as_slice());
    // The quaternion of the same angles rotates the same way, and gives
    // the angles back.
    let q = Quaternion::from_euler(r, p, y);
    assert!((q.rotate(&Vector3::x()) - forward).amax() < 1e-15);
    let angles = q.to_euler();
    assert!((angles - Vector3::new(r, p, y)).amax() < 1e-15);
    // Halfway from level flight by slerp: half the rotation angle.
    let half = slerp(&Quaternion::identity(), &q, 0.5);
    println!(
        "   rotation angle {:.4} deg, halfway by slerp {:.4} deg",
        q.to_rotation_vector().norm() * degrees,
        half.to_rotation_vector().norm() * degrees
    );

    println!("3. Rates by finite differences");
    let rate = |f: &[f64]| gradient(f, grid, Order::Second, Order::First);
    let (roll_rate, yaw_rate) = (rate(&roll)?, rate(&yaw)?);
    let peak = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs())) * degrees;
    println!(
        "   peak roll rate {:.3} deg/s, peak yaw rate {:.3} deg/s",
        peak(&roll_rate),
        peak(&yaw_rate)
    );

    println!("4. Heading from the integrated yaw rate");
    let heading: f64 = integrate_discrete_intervals(
        &yaw_rate,
        grid,
        true,
        DiscreteMethod::Simpson,
        Endpoints::LowerOrder,
    )?
    .iter()
    .sum();
    let error = (heading - yaw[n - 1]).abs() * degrees;
    println!(
        "   integrated {:.4} deg, direct {:.4} deg, error {error:.2e} deg",
        heading * degrees,
        yaw[n - 1] * degrees
    );
    assert!(error < 0.05);

    println!("5. Smoothness: integrated squared curvature");
    let curvature = |f: &[f64]| -> mercury::Result<f64> {
        Ok(
            integrate_discrete_squared_curvature(f, grid, CurvatureMethod::HybridSimpsonCubic)?
                .iter()
                .sum(),
        )
    };
    println!(
        "   roll {:.4}, yaw {:.6} (lower is smoother)",
        curvature(&roll)?,
        curvature(&yaw)?
    );

    println!("6. Sensitivity of the final heading to the bank angle");
    let f = Function::trace("heading", &[("bank", 1)], &["yaw"], |x| {
        let [_, _, yaw] = maneuver(x[0][0], &t);
        vec![vec![yaw[n - 1]]]
    })?;
    let exact = f.jacobian(0, 0)?.eval(&[&[bank]])?[0][0];
    let h = 1e-6;
    let fd = (maneuver(bank + h, &t)[2][n - 1] - maneuver(bank - h, &t)[2][n - 1]) / (2.0 * h);
    println!("   d(heading)/d(bank) = {exact:.6} exact, {fd:.6} by finite difference");
    assert!((exact - fd).abs() < 1e-6);

    println!("7. Summary");
    println!(
        "{:>8}{:>12}{:>12}{:>14}",
        "t (s)", "roll (deg)", "yaw (deg)", "yaw rate"
    );
    for i in (0..n).step_by(10) {
        println!(
            "{:>8.2}{:>12.2}{:>12.2}{:>14.2}",
            t[i],
            roll[i] * degrees,
            yaw[i] * degrees,
            yaw_rate[i] * degrees
        );
    }
    Ok(())
}
