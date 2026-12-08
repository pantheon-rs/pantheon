//! A torque-free box spun near its intermediate axis: the spin flips over
//! again and again (the Dzhanibekov effect) while energy and angular
//! momentum stay put. The state goes to an integrator as a 13-vector.

use atlas::linalg::{SVector, Vector3};
use atlas::quaternion::Quaternion;
use vulcan::mass::MassProperties;
use vulcan::rigid_body::{RigidBodyState, derivative};

/// One classical Runge-Kutta step.
fn rk4(
    x: &SVector<f64, 13>,
    dt: f64,
    f: impl Fn(&SVector<f64, 13>) -> SVector<f64, 13>,
) -> SVector<f64, 13> {
    let k1 = f(x);
    let k2 = f(&(x + k1 * (dt / 2.0)));
    let k3 = f(&(x + k2 * (dt / 2.0)));
    let k4 = f(&(x + k3 * dt));
    x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
}

fn main() {
    // A wing nut, roughly: 0.2 kg, edges 8, 4 and 1 cm.
    let body = MassProperties::solid_box(0.2, [0.08, 0.04, 0.01], Vector3::zeros());
    body.check_physical().expect("a physical body");
    let inertia = body.inertia_kgm2;
    // Spin at 10 rad/s about body y, the intermediate axis (Ixx < Iyy <
    // Izz), with a small nudge.
    let mut state = RigidBodyState {
        r_m: Vector3::zeros(),
        v_body_mps: Vector3::zeros(),
        q_ref_from_body: Quaternion::identity(),
        omega_body_radps: Vector3::new(0.01, 10.0, 0.0),
    };
    let energy =
        |s: &RigidBodyState<f64>| 0.5 * s.omega_body_radps.dot(&(inertia * s.omega_body_radps));
    let momentum =
        |s: &RigidBodyState<f64>| s.q_ref_from_body.rotate(&(inertia * s.omega_body_radps));
    let (e0, h0) = (energy(&state), momentum(&state));
    let zero = Vector3::zeros();
    let dt = 1e-4;

    println!(
        "{:>6} {:>8} {:>8} {:>8} {:>12} {:>12}",
        "t s", "ωx", "ωy", "ωz", "ΔE/E", "|ΔH|/|H|"
    );
    for step in 0..=60_000 {
        if step % 3_000 == 0 {
            let w = state.omega_body_radps;
            println!(
                "{:>6.1} {:>8.3} {:>8.3} {:>8.3} {:>12.2e} {:>12.2e}",
                f64::from(step) * dt,
                w.x,
                w.y,
                w.z,
                (energy(&state) - e0) / e0,
                (momentum(&state) - h0).norm() / h0.norm(),
            );
        }
        let x = rk4(&state.to_vector(), dt, |x| {
            derivative(&RigidBodyState::from_vector(x), &zero, &zero, &body).to_vector()
        });
        state = RigidBodyState::from_vector(&x);
        // The derivative leaves normalization to its caller.
        state.q_ref_from_body = state.q_ref_from_body.normalized();
    }
}
