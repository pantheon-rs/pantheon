//! A bank-to-turn aircraft rolled into a coordinated 3°/s turn by a
//! second-order autopilot: bank follows its command, lift follows bank so
//! the turn stays level, and the point-mass state traces the circle.

use atlas::linalg::Vector3;
use vulcan::guided::{bank_for_turn_rad, second_order_response, velocity_rate_btt_mps2};
use vulcan::point_mass::velocity_ned_mps;
use vulcan::vehicle_frames::flight_path_angles_rad;

fn main() {
    let (mass_kg, g) = (1_200.0, 9.806_65);
    let speed = 120.0;
    let turn_cmd = 3f64.to_radians();
    let phi_cmd = bank_for_turn_rad(speed, turn_cmd, g);
    // Bank responds at 2 rad/s natural frequency, damping 0.7.
    let (wn, zeta) = (2.0, 0.7);

    let mut r_ned = Vector3::new(0.0, 0.0, -1_500.0);
    let mut v_ned = velocity_ned_mps(speed, 0.0, 0.0);
    let (mut phi, mut phi_dot) = (0.0_f64, 0.0_f64);
    let dt = 0.01;
    println!(
        "{:>6} {:>8} {:>9} {:>10} {:>10} {:>9}",
        "t s", "bank °", "course °", "north m", "east m", "alt m"
    );
    for step in 0..=12_000_u32 {
        let t = f64::from(step) * dt;
        let (gamma, chi) = flight_path_angles_rad(&v_ned);
        if step % 1_000 == 0 {
            println!(
                "{t:>6.0} {:>8.2} {:>9.2} {:>10.1} {:>10.1} {:>9.2}",
                phi.to_degrees(),
                chi.to_degrees().rem_euclid(360.0),
                r_ned.x,
                r_ned.y,
                -r_ned.z
            );
        }
        // Lift holds the vertical balance at the current bank; thrust
        // balances drag.
        let lift_n = mass_kg * g / phi.cos();
        let a = velocity_rate_btt_mps2(3_000.0, 3_000.0, lift_n, mass_kg, g, gamma, chi, phi);
        let bank_accel = second_order_response(phi, phi_dot, phi_cmd, wn, zeta);
        // Semi-implicit Euler; a real run would hand the state to an
        // integrator.
        v_ned += a * dt;
        r_ned += v_ned * dt;
        phi_dot += bank_accel * dt;
        phi += phi_dot * dt;
    }
    println!();
    println!(
        "commanded bank {:.2}°, load factor {:.3}, turn radius {:.0} m",
        phi_cmd.to_degrees(),
        1.0 / phi_cmd.cos(),
        speed / turn_cmd
    );
}
