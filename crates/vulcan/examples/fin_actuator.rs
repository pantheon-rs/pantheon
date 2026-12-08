//! A fin actuator: the command passes a rate limit, drives a 15 Hz,
//! ζ = 0.6 second-order servo sampled at 1 kHz, and reaches the fin
//! through gear backlash. The servo alone is checked against its
//! continuous step response, and a state-space model of the same servo is
//! discretized four ways.

use atlas::linalg::{SMatrix, Vector2};
use vulcan::linear_systems::{
    SecondOrder, backward_euler, forward_euler, second_order_step_response, tustin, zoh,
};
use vulcan::nonlinear_elements::{hysteresis, rate_limit};

fn main() {
    let (wn, zeta, dt) = (2.0 * core::f64::consts::PI * 15.0, 0.6, 1e-3);
    let servo = SecondOrder::new(wn, zeta, 1.0, dt);
    let (max_rate_dps, backlash_deg) = (300.0, 0.2);

    let command_deg = 10.0;
    let (mut limited, mut x, mut fin) = (0.0, Vector2::zeros(), 0.0);
    let mut free = Vector2::zeros();
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>14}",
        "t ms", "limited °", "servo °", "fin °", "unlimited err"
    );
    for k in 1..=80_u32 {
        limited = rate_limit(limited, command_deg, max_rate_dps, dt);
        x = servo.step(&x, limited);
        fin = hysteresis(x[0], fin, backlash_deg);
        // Without the rate limit, the servo sits on its continuous step
        // response at every sample.
        free = servo.step(&free, command_deg);
        let t = f64::from(k) * dt;
        let exact = second_order_step_response(wn, zeta, command_deg, t);
        if k % 8 == 0 {
            println!(
                "{:>6.0} {limited:>10.3} {:>10.3} {fin:>10.3} {:>14.1e}",
                t * 1e3,
                x[0],
                free[0] - exact
            );
        }
    }

    // The same servo as ẋ = A x + B u, discretized four ways.
    let a = SMatrix::<f64, 2, 2>::new(0.0, 1.0, -wn * wn, -2.0 * zeta * wn);
    let b = SMatrix::<f64, 2, 1>::new(0.0, wn * wn);
    println!();
    println!(
        "{:>9} {:>12}  (A_d against the exact coefficients)",
        "method", "max error"
    );
    let exact = servo.a;
    let report =
        |name: &str, ad: SMatrix<f64, 2, 2>| println!("{name:>9} {:>12.2e}", (ad - exact).amax());
    report("zoh", zoh(&a, &b, dt).expect("finite").0);
    report("tustin", tustin(&a, &b, dt).expect("regular").0);
    report("forward", forward_euler(&a, &b, dt).0);
    report("backward", backward_euler(&a, &b, dt).expect("regular").0);
}
